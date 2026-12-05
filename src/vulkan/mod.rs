//! Backend GPU portatil Vulkan 1.1+ (`T-R5.2`: Linux/Windows NVIDIA, AMD, Intel e macOS MoltenVK).
//!
//! - Zero dependencia de Cargo e zero dependencia de Vulkan SDK em tempo de compilacao.
//! - Shaders SPIR-V pre-compilados de GLSL 4.50 core (`src/vulkan/shaders/*.comp`), usando pares
//!   FP16 empacotados em `uint` (`unpackHalf2x16`/`packHalf2x16`) + acumulacao/softmax/norm em FP32.
//! - Descriptor sets pre-alocados por camada e todas as 16 camadas em 1 unico `VkCommandBuffer`.

mod ffi;

use std::ffi::{c_void, CString};
use std::sync::Mutex;

use crate::config::{ModelConfig, ModelMode};
use crate::model::validate_mrl_dim;
use crate::ops::Rope;
use crate::tokenizer::PackedBatch;
use crate::weights::{WeightTensor, Weights};
use ffi::*;

const ALIGN_BYTES: usize = 256;
const NUM_KERNELS: usize = 9;

const K_EMBED_LOOKUP: usize = 0;
const K_GEMM_F16_F32: usize = 1;
const K_ADD_RMS_NORM_F16: usize = 2;
const K_ADD_RMS_NORM_F32: usize = 3;
const K_ROPE_QKV_HM: usize = 4;
const K_ATTENTION_FLASH: usize = 5;
const K_GEGLU_F16: usize = 6;
const K_POOL_MEAN_L2: usize = 7;
const K_RERANK_HEAD: usize = 8;

const KERNEL_BINDINGS: [u32; NUM_KERNELS] = [3, 3, 4, 4, 7, 6, 2, 3, 4];

const SPV_BYTES: [&[u8]; NUM_KERNELS] = [
    include_bytes!("spv/embed_lookup.spv"),
    include_bytes!("spv/gemm_f16_f32.spv"),
    include_bytes!("spv/add_rms_norm_f16.spv"),
    include_bytes!("spv/add_rms_norm_f32.spv"),
    include_bytes!("spv/rope_qkv_to_hm_f16.spv"),
    include_bytes!("spv/attention_flash_hm.spv"),
    include_bytes!("spv/geglu_f16.spv"),
    include_bytes!("spv/pool_mean_l2_f32.spv"),
    include_bytes!("spv/rerank_head_f32.spv"),
];

#[repr(C)]
struct EmbedParams {
    t: u32,
    e: u32,
}

#[repr(C)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
struct RmsParams {
    t: u32,
    h: u32,
    eps: f32,
    has_proj: u32,
}

#[repr(C)]
struct RopeParams {
    t: u32,
    num_heads: u32,
    head_dim: u32,
}

#[repr(C)]
struct AttnParams {
    t: u32,
    num_heads: u32,
    half_window: u32,
    scale: f32,
}

#[repr(C)]
struct GegluParams {
    t: u32,
    ffn: u32,
}

#[repr(C)]
struct PoolParams {
    b: u32,
    h: u32,
    dim: u32,
}

#[repr(C)]
struct RerankParams {
    b: u32,
    h: u32,
    bias: f32,
}

fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

fn vk_check(rc: VkResult, what: &str) -> Result<(), String> {
    if rc == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!("Vulkan {what} falhou (VkResult={rc})"))
    }
}

struct VkDeviceFns {
    destroy_device: PfnDestroyDevice,
    get_device_queue: PfnGetDeviceQueue,
    create_buffer: PfnCreateBuffer,
    destroy_buffer: PfnDestroyBuffer,
    get_buffer_memory_requirements: PfnGetBufferMemoryRequirements,
    allocate_memory: PfnAllocateMemory,
    free_memory: PfnFreeMemory,
    bind_buffer_memory: PfnBindBufferMemory,
    map_memory: PfnMapMemory,
    unmap_memory: PfnUnmapMemory,
    create_shader_module: PfnCreateShaderModule,
    destroy_shader_module: PfnDestroyShaderModule,
    create_descriptor_set_layout: PfnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: PfnDestroyDescriptorSetLayout,
    create_pipeline_layout: PfnCreatePipelineLayout,
    destroy_pipeline_layout: PfnDestroyPipelineLayout,
    create_compute_pipelines: PfnCreateComputePipelines,
    destroy_pipeline: PfnDestroyPipeline,
    create_descriptor_pool: PfnCreateDescriptorPool,
    destroy_descriptor_pool: PfnDestroyDescriptorPool,
    allocate_descriptor_sets: PfnAllocateDescriptorSets,
    update_descriptor_sets: PfnUpdateDescriptorSets,
    create_command_pool: PfnCreateCommandPool,
    destroy_command_pool: PfnDestroyCommandPool,
    allocate_command_buffers: PfnAllocateCommandBuffers,
    reset_command_buffer: PfnResetCommandBuffer,
    begin_command_buffer: PfnBeginCommandBuffer,
    end_command_buffer: PfnEndCommandBuffer,
    cmd_bind_pipeline: PfnCmdBindPipeline,
    cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    cmd_push_constants: PfnCmdPushConstants,
    cmd_dispatch: PfnCmdDispatch,
    cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    cmd_copy_buffer: PfnCmdCopyBuffer,
    queue_submit: PfnQueueSubmit,
    queue_wait_idle: PfnQueueWaitIdle,
    create_fence: PfnCreateFence,
    destroy_fence: PfnDestroyFence,
    wait_for_fences: PfnWaitForFences,
    reset_fences: PfnResetFences,
}

struct VkContext {
    _entry: VkEntry,
    instance: VkInstance,
    destroy_instance: PfnDestroyInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    mem_props: VkPhysicalDeviceMemoryProperties,
    name: String,
    set_layouts: [VkDescriptorSetLayout; NUM_KERNELS],
    pipe_layouts: [VkPipelineLayout; NUM_KERNELS],
    pipelines: [VkPipeline; NUM_KERNELS],
    fns: VkDeviceFns,
}

// SAFETY: acesso mutavel ao command buffer, queue e workspace e serializado via `Mutex<VkWorkspace>`.
unsafe impl Send for VkContext {}
unsafe impl Sync for VkContext {}

struct VkBuf {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    size: usize,
    mapped: *mut u8,
    device_local: bool,
}

// SAFETY: `mapped` aponta para `VkDeviceMemory` host-coherent valida enquanto `VkBuf` viver.
unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

impl VkBuf {
    fn write_slice<T: Copy>(&mut self, byte_offset: usize, data: &[T]) {
        assert!(!self.mapped.is_null(), "VkBuf nao esta mapeado em host");
        let bytes = std::mem::size_of_val(data);
        assert!(byte_offset + bytes <= self.size);
        // SAFETY: `mapped..mapped+size` e valido e coerente.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                self.mapped.add(byte_offset),
                bytes,
            );
        }
    }

    fn read_f32(&self, count: usize) -> Vec<f32> {
        assert!(!self.mapped.is_null(), "VkBuf nao esta mapeado em host");
        assert!(count * 4 <= self.size);
        let mut out = vec![0.0f32; count];
        // SAFETY: `mapped` e alinhado (VkDeviceMemory e alinhado a >= 256 bytes).
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped as *const f32, out.as_mut_ptr(), count);
        }
        out
    }
}

struct PickedGpu {
    instance: VkInstance,
    destroy_instance: PfnDestroyInstance,
    phys: VkPhysicalDevice,
    queue_family: u32,
    name: String,
    mem_props: VkPhysicalDeviceMemoryProperties,
    has_portability_subset: bool,
    create_device: PfnCreateDevice,
    get_dev_proc: PfnGetDeviceProcAddr,
}

fn create_instance_and_pick_gpu(entry: &VkEntry) -> Result<PickedGpu, String> {
    unsafe {
        let enum_inst_ext: PfnEnumerateInstanceExtensionProperties = entry.load_instance_fn(
            std::ptr::null_mut(),
            "vkEnumerateInstanceExtensionProperties",
        )?;
        let create_instance: PfnCreateInstance =
            entry.load_instance_fn(std::ptr::null_mut(), "vkCreateInstance")?;

        let mut ext_count = 0u32;
        vk_check(
            enum_inst_ext(std::ptr::null(), &mut ext_count, std::ptr::null_mut()),
            "EnumerateInstanceExtensionProperties(count)",
        )?;
        let mut exts = vec![
            VkExtensionProperties {
                extensionName: [0; 256],
                specVersion: 0,
            };
            ext_count as usize
        ];
        if ext_count > 0 {
            vk_check(
                enum_inst_ext(std::ptr::null(), &mut ext_count, exts.as_mut_ptr()),
                "EnumerateInstanceExtensionProperties",
            )?;
        }
        let has_portability = exts
            .iter()
            .any(|e| c_str_to_string(&e.extensionName) == "VK_KHR_portability_enumeration");

        let app_name = CString::new("atlantico").unwrap();
        let port_ext = CString::new("VK_KHR_portability_enumeration").unwrap();
        let mut inst_exts = Vec::new();
        let mut flags = 0u32;
        if has_portability {
            inst_exts.push(port_ext.as_ptr());
            flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: std::ptr::null(),
            pApplicationName: app_name.as_ptr(),
            applicationVersion: 1,
            pEngineName: app_name.as_ptr(),
            engineVersion: 1,
            apiVersion: VK_API_VERSION_1_1,
        };
        let inst_ci = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: std::ptr::null(),
            enabledExtensionCount: inst_exts.len() as u32,
            ppEnabledExtensionNames: inst_exts.as_ptr(),
        };
        let mut instance: VkInstance = std::ptr::null_mut();
        vk_check(
            create_instance(&inst_ci, std::ptr::null(), &mut instance),
            "CreateInstance",
        )?;

        let destroy_instance: PfnDestroyInstance =
            entry.load_instance_fn(instance, "vkDestroyInstance")?;
        let enum_phys: PfnEnumeratePhysicalDevices =
            entry.load_instance_fn(instance, "vkEnumeratePhysicalDevices")?;
        let get_props: PfnGetPhysicalDeviceProperties =
            entry.load_instance_fn(instance, "vkGetPhysicalDeviceProperties")?;
        let get_mem_props: PfnGetPhysicalDeviceMemoryProperties =
            entry.load_instance_fn(instance, "vkGetPhysicalDeviceMemoryProperties")?;
        let get_qf_props: PfnGetPhysicalDeviceQueueFamilyProperties =
            entry.load_instance_fn(instance, "vkGetPhysicalDeviceQueueFamilyProperties")?;
        let enum_dev_ext: PfnEnumerateDeviceExtensionProperties =
            entry.load_instance_fn(instance, "vkEnumerateDeviceExtensionProperties")?;
        let create_device: PfnCreateDevice = entry.load_instance_fn(instance, "vkCreateDevice")?;
        let get_dev_proc: PfnGetDeviceProcAddr =
            entry.load_instance_fn(instance, "vkGetDeviceProcAddr")?;

        let mut dev_count = 0u32;
        vk_check(
            enum_phys(instance, &mut dev_count, std::ptr::null_mut()),
            "EnumeratePhysicalDevices(count)",
        )?;
        if dev_count == 0 {
            destroy_instance(instance, std::ptr::null());
            return Err("nenhuma GPU Vulkan encontrada".into());
        }
        let mut phys_devs = vec![std::ptr::null_mut(); dev_count as usize];
        vk_check(
            enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()),
            "EnumeratePhysicalDevices",
        )?;

        // Seleciona melhor GPU com fila compute (Discrete > Integrated > Virtual > Outro)
        let mut best: Option<(u32, VkPhysicalDevice, u32, String)> = None;
        for &pd in &phys_devs {
            let mut props: VkPhysicalDevicePropertiesRaw = std::mem::zeroed();
            get_props(pd, &mut props);
            let mut qf_count = 0u32;
            get_qf_props(pd, &mut qf_count, std::ptr::null_mut());
            let mut qfs = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qf_count as usize];
            get_qf_props(pd, &mut qf_count, qfs.as_mut_ptr());

            let Some(qf_idx) = qfs
                .iter()
                .position(|q| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };
            let rank = match props.deviceType {
                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 3,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 2,
                VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 1,
                _ => 0,
            };
            if best.as_ref().is_none_or(|b| rank > b.0) {
                best = Some((rank, pd, qf_idx as u32, c_str_to_string(&props.deviceName)));
            }
        }
        let Some((_, phys, queue_family, name)) = best else {
            destroy_instance(instance, std::ptr::null());
            return Err("nenhuma GPU Vulkan com fila compute disponivel".into());
        };

        let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
        get_mem_props(phys, &mut mem_props);

        let mut d_ext_count = 0u32;
        let _ = enum_dev_ext(
            phys,
            std::ptr::null(),
            &mut d_ext_count,
            std::ptr::null_mut(),
        );
        let mut d_exts = vec![
            VkExtensionProperties {
                extensionName: [0; 256],
                specVersion: 0,
            };
            d_ext_count as usize
        ];
        if d_ext_count > 0 {
            let _ = enum_dev_ext(
                phys,
                std::ptr::null(),
                &mut d_ext_count,
                d_exts.as_mut_ptr(),
            );
        }
        let has_portability_subset = d_exts
            .iter()
            .any(|e| c_str_to_string(&e.extensionName) == "VK_KHR_portability_subset");

        Ok(PickedGpu {
            instance,
            destroy_instance,
            phys,
            queue_family,
            name,
            mem_props,
            has_portability_subset,
            create_device,
            get_dev_proc,
        })
    }
}

pub fn probe_device_name() -> Option<String> {
    let entry = VkEntry::load().ok()?;
    let g = create_instance_and_pick_gpu(&entry).ok()?;
    // SAFETY: instancia valida criada em `create_instance_and_pick_gpu`.
    unsafe {
        (g.destroy_instance)(g.instance, std::ptr::null());
    }
    Some(g.name)
}

pub fn is_available() -> bool {
    probe_device_name().is_some()
}

impl VkContext {
    fn new() -> Result<Self, String> {
        let entry = VkEntry::load()?;
        let PickedGpu {
            instance,
            destroy_instance,
            phys,
            queue_family,
            name,
            mem_props,
            has_portability_subset,
            create_device,
            get_dev_proc,
        } = create_instance_and_pick_gpu(&entry)?;

        unsafe {
            let prio = 1.0f32;
            let q_ci = VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                queueFamilyIndex: queue_family,
                queueCount: 1,
                pQueuePriorities: &prio,
            };
            let subset_ext = CString::new("VK_KHR_portability_subset").unwrap();
            let dev_exts: Vec<*const std::ffi::c_char> = if has_portability_subset {
                vec![subset_ext.as_ptr()]
            } else {
                Vec::new()
            };
            let dev_ci = VkDeviceCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &q_ci,
                enabledLayerCount: 0,
                ppEnabledLayerNames: std::ptr::null(),
                enabledExtensionCount: dev_exts.len() as u32,
                ppEnabledExtensionNames: dev_exts.as_ptr(),
                pEnabledFeatures: std::ptr::null(),
            };
            let mut device: VkDevice = std::ptr::null_mut();
            if let Err(e) = vk_check(
                create_device(phys, &dev_ci, std::ptr::null(), &mut device),
                "CreateDevice",
            ) {
                destroy_instance(instance, std::ptr::null());
                return Err(e);
            }

            let fns = VkDeviceFns {
                destroy_device: load_device_fn(get_dev_proc, device, "vkDestroyDevice")?,
                get_device_queue: load_device_fn(get_dev_proc, device, "vkGetDeviceQueue")?,
                create_buffer: load_device_fn(get_dev_proc, device, "vkCreateBuffer")?,
                destroy_buffer: load_device_fn(get_dev_proc, device, "vkDestroyBuffer")?,
                get_buffer_memory_requirements: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkGetBufferMemoryRequirements",
                )?,
                allocate_memory: load_device_fn(get_dev_proc, device, "vkAllocateMemory")?,
                free_memory: load_device_fn(get_dev_proc, device, "vkFreeMemory")?,
                bind_buffer_memory: load_device_fn(get_dev_proc, device, "vkBindBufferMemory")?,
                map_memory: load_device_fn(get_dev_proc, device, "vkMapMemory")?,
                unmap_memory: load_device_fn(get_dev_proc, device, "vkUnmapMemory")?,
                create_shader_module: load_device_fn(get_dev_proc, device, "vkCreateShaderModule")?,
                destroy_shader_module: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkDestroyShaderModule",
                )?,
                create_descriptor_set_layout: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkCreateDescriptorSetLayout",
                )?,
                destroy_descriptor_set_layout: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkDestroyDescriptorSetLayout",
                )?,
                create_pipeline_layout: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkCreatePipelineLayout",
                )?,
                destroy_pipeline_layout: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkDestroyPipelineLayout",
                )?,
                create_compute_pipelines: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkCreateComputePipelines",
                )?,
                destroy_pipeline: load_device_fn(get_dev_proc, device, "vkDestroyPipeline")?,
                create_descriptor_pool: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkCreateDescriptorPool",
                )?,
                destroy_descriptor_pool: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkDestroyDescriptorPool",
                )?,
                allocate_descriptor_sets: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkAllocateDescriptorSets",
                )?,
                update_descriptor_sets: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkUpdateDescriptorSets",
                )?,
                create_command_pool: load_device_fn(get_dev_proc, device, "vkCreateCommandPool")?,
                destroy_command_pool: load_device_fn(get_dev_proc, device, "vkDestroyCommandPool")?,
                allocate_command_buffers: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkAllocateCommandBuffers",
                )?,
                reset_command_buffer: load_device_fn(get_dev_proc, device, "vkResetCommandBuffer")?,
                begin_command_buffer: load_device_fn(get_dev_proc, device, "vkBeginCommandBuffer")?,
                end_command_buffer: load_device_fn(get_dev_proc, device, "vkEndCommandBuffer")?,
                cmd_bind_pipeline: load_device_fn(get_dev_proc, device, "vkCmdBindPipeline")?,
                cmd_bind_descriptor_sets: load_device_fn(
                    get_dev_proc,
                    device,
                    "vkCmdBindDescriptorSets",
                )?,
                cmd_push_constants: load_device_fn(get_dev_proc, device, "vkCmdPushConstants")?,
                cmd_dispatch: load_device_fn(get_dev_proc, device, "vkCmdDispatch")?,
                cmd_pipeline_barrier: load_device_fn(get_dev_proc, device, "vkCmdPipelineBarrier")?,
                cmd_copy_buffer: load_device_fn(get_dev_proc, device, "vkCmdCopyBuffer")?,
                queue_submit: load_device_fn(get_dev_proc, device, "vkQueueSubmit")?,
                queue_wait_idle: load_device_fn(get_dev_proc, device, "vkQueueWaitIdle")?,
                create_fence: load_device_fn(get_dev_proc, device, "vkCreateFence")?,
                destroy_fence: load_device_fn(get_dev_proc, device, "vkDestroyFence")?,
                wait_for_fences: load_device_fn(get_dev_proc, device, "vkWaitForFences")?,
                reset_fences: load_device_fn(get_dev_proc, device, "vkResetFences")?,
            };

            let mut queue: VkQueue = std::ptr::null_mut();
            (fns.get_device_queue)(device, queue_family, 0, &mut queue);

            let cp_ci = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: queue_family,
            };
            let mut cmd_pool: VkCommandPool = 0;
            vk_check(
                (fns.create_command_pool)(device, &cp_ci, std::ptr::null(), &mut cmd_pool),
                "CreateCommandPool",
            )?;

            let cb_ai = VkCommandBufferAllocateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: std::ptr::null(),
                commandPool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 1,
            };
            let mut cmd_buf: VkCommandBuffer = std::ptr::null_mut();
            vk_check(
                (fns.allocate_command_buffers)(device, &cb_ai, &mut cmd_buf),
                "AllocateCommandBuffers",
            )?;

            let fence_ci = VkFenceCreateInfo {
                sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
            };
            let mut fence: VkFence = 0;
            vk_check(
                (fns.create_fence)(device, &fence_ci, std::ptr::null(), &mut fence),
                "CreateFence",
            )?;

            let mut set_layouts = [0u64; NUM_KERNELS];
            let mut pipe_layouts = [0u64; NUM_KERNELS];
            let mut pipelines = [0u64; NUM_KERNELS];
            let entry_main = CString::new("main").unwrap();

            for k in 0..NUM_KERNELS {
                let n_bind = KERNEL_BINDINGS[k];
                let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..n_bind)
                    .map(|b| VkDescriptorSetLayoutBinding {
                        binding: b,
                        descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        descriptorCount: 1,
                        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                        pImmutableSamplers: std::ptr::null(),
                    })
                    .collect();
                let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                    sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    bindingCount: n_bind,
                    pBindings: bindings.as_ptr(),
                };
                vk_check(
                    (fns.create_descriptor_set_layout)(
                        device,
                        &dsl_ci,
                        std::ptr::null(),
                        &mut set_layouts[k],
                    ),
                    "CreateDescriptorSetLayout",
                )?;

                let pc = VkPushConstantRange {
                    stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                    offset: 0,
                    size: 16,
                };
                let pl_ci = VkPipelineLayoutCreateInfo {
                    sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    setLayoutCount: 1,
                    pSetLayouts: &set_layouts[k],
                    pushConstantRangeCount: 1,
                    pPushConstantRanges: &pc,
                };
                vk_check(
                    (fns.create_pipeline_layout)(
                        device,
                        &pl_ci,
                        std::ptr::null(),
                        &mut pipe_layouts[k],
                    ),
                    "CreatePipelineLayout",
                )?;

                let spv_u32: Vec<u32> = SPV_BYTES[k]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                let sm_ci = VkShaderModuleCreateInfo {
                    sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    codeSize: spv_u32.len() * 4,
                    pCode: spv_u32.as_ptr(),
                };
                let mut module: VkShaderModule = 0;
                vk_check(
                    (fns.create_shader_module)(device, &sm_ci, std::ptr::null(), &mut module),
                    "CreateShaderModule",
                )?;

                let cp_info = VkComputePipelineCreateInfo {
                    sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    stage: VkPipelineShaderStageCreateInfo {
                        sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        pNext: std::ptr::null(),
                        flags: 0,
                        stage: VK_SHADER_STAGE_COMPUTE_BIT,
                        module,
                        pName: entry_main.as_ptr(),
                        pSpecializationInfo: std::ptr::null(),
                    },
                    layout: pipe_layouts[k],
                    basePipelineHandle: 0,
                    basePipelineIndex: -1,
                };
                let res = (fns.create_compute_pipelines)(
                    device,
                    0,
                    1,
                    &cp_info,
                    std::ptr::null(),
                    &mut pipelines[k],
                );
                (fns.destroy_shader_module)(device, module, std::ptr::null());
                vk_check(res, "CreateComputePipelines")?;
            }

            Ok(Self {
                _entry: entry,
                instance,
                destroy_instance,
                device,
                queue,
                cmd_pool,
                cmd_buf,
                fence,
                mem_props,
                name,
                set_layouts,
                pipe_layouts,
                pipelines,
                fns,
            })
        }
    }

    fn find_memory_type(&self, type_bits: u32, required: VkFlags) -> Option<u32> {
        (0..self.mem_props.memoryTypeCount).find(|&i| {
            (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memoryTypes[i as usize].propertyFlags & required) == required
        })
    }

    fn alloc_buf(&self, bytes: usize, usage: VkFlags, host_visible: bool) -> Result<VkBuf, String> {
        let size = align_up(bytes.max(ALIGN_BYTES), ALIGN_BYTES);
        unsafe {
            let b_ci = VkBufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                size: size as VkDeviceSize,
                usage,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: std::ptr::null(),
            };
            let mut buffer: VkBuffer = 0;
            vk_check(
                (self.fns.create_buffer)(self.device, &b_ci, std::ptr::null(), &mut buffer),
                "CreateBuffer",
            )?;

            let mut req: VkMemoryRequirements = std::mem::zeroed();
            (self.fns.get_buffer_memory_requirements)(self.device, buffer, &mut req);

            let mem_idx = if host_visible {
                self.find_memory_type(
                    req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )
                .or_else(|| {
                    self.find_memory_type(
                        req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    )
                })
            } else {
                self.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                    .or_else(|| self.find_memory_type(req.memoryTypeBits, 0))
            }
            .ok_or_else(|| "tipo de memoria Vulkan compativel nao encontrado".to_string())?;

            let alloc_info = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: std::ptr::null(),
                allocationSize: req.size,
                memoryTypeIndex: mem_idx,
            };
            let mut memory: VkDeviceMemory = 0;
            if let Err(e) = vk_check(
                (self.fns.allocate_memory)(self.device, &alloc_info, std::ptr::null(), &mut memory),
                "AllocateMemory",
            ) {
                (self.fns.destroy_buffer)(self.device, buffer, std::ptr::null());
                return Err(e);
            }
            if let Err(e) = vk_check(
                (self.fns.bind_buffer_memory)(self.device, buffer, memory, 0),
                "BindBufferMemory",
            ) {
                (self.fns.free_memory)(self.device, memory, std::ptr::null());
                (self.fns.destroy_buffer)(self.device, buffer, std::ptr::null());
                return Err(e);
            }

            let mapped = if host_visible {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                vk_check(
                    (self.fns.map_memory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut ptr),
                    "MapMemory",
                )?;
                ptr as *mut u8
            } else {
                std::ptr::null_mut()
            };

            let device_local = (self.mem_props.memoryTypes[mem_idx as usize].propertyFlags
                & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                != 0;
            Ok(VkBuf {
                buffer,
                memory,
                size,
                mapped,
                device_local,
            })
        }
    }

    fn free_buf(&self, buf: &mut VkBuf) {
        unsafe {
            if !buf.mapped.is_null() {
                (self.fns.unmap_memory)(self.device, buf.memory);
                buf.mapped = std::ptr::null_mut();
            }
            if buf.buffer != 0 {
                (self.fns.destroy_buffer)(self.device, buf.buffer, std::ptr::null());
                buf.buffer = 0;
            }
            if buf.memory != 0 {
                (self.fns.free_memory)(self.device, buf.memory, std::ptr::null());
                buf.memory = 0;
            }
        }
    }

    /// Cria buffer `DEVICE_LOCAL` de pesos: se `HOST_VISIBLE | DEVICE_LOCAL` disponivel (UMA/ReBAR),
    /// grava direto zero-copy; senao copia via buffer staging temporario 1 unica vez.
    fn upload_device_buf(&self, data: &[u8]) -> Result<VkBuf, String> {
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let mut buf = self.alloc_buf(data.len(), usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)?;
        buf.write_slice(0, data);
        if buf.device_local {
            return Ok(buf);
        }

        // GPU discreta sem ReBAR: copia via staging para VRAM dedicada
        let dev_buf = self.alloc_buf(data.len(), usage, false)?;
        let res = self.copy_buffer_sync(&buf, &dev_buf, data.len());
        self.free_buf(&mut buf);
        res?;
        Ok(dev_buf)
    }

    fn copy_buffer_sync(&self, src: &VkBuf, dst: &VkBuf, len: usize) -> Result<(), String> {
        unsafe {
            vk_check(
                (self.fns.reset_command_buffer)(self.cmd_buf, 0),
                "ResetCommandBuffer",
            )?;
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: std::ptr::null(),
            };
            vk_check(
                (self.fns.begin_command_buffer)(self.cmd_buf, &bi),
                "BeginCommandBuffer",
            )?;
            let region = VkBufferCopy {
                srcOffset: 0,
                dstOffset: 0,
                size: len as VkDeviceSize,
            };
            (self.fns.cmd_copy_buffer)(self.cmd_buf, src.buffer, dst.buffer, 1, &region);
            vk_check(
                (self.fns.end_command_buffer)(self.cmd_buf),
                "EndCommandBuffer",
            )?;
            self.submit_and_wait()
        }
    }

    fn submit_and_wait(&self) -> Result<(), String> {
        unsafe {
            vk_check(
                (self.fns.reset_fences)(self.device, 1, &self.fence),
                "ResetFences",
            )?;
            let si = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: std::ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: std::ptr::null(),
                pWaitDstStageMask: std::ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &self.cmd_buf,
                signalSemaphoreCount: 0,
                pSignalSemaphores: std::ptr::null(),
            };
            vk_check(
                (self.fns.queue_submit)(self.queue, 1, &si, self.fence),
                "QueueSubmit",
            )?;
            vk_check(
                (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX),
                "WaitForFences",
            )
        }
    }

    fn alloc_and_write_set(
        &self,
        pool: VkDescriptorPool,
        kernel_id: usize,
        bindings: &[(&VkBuf, u64, u64)],
    ) -> Result<VkDescriptorSet, String> {
        assert_eq!(bindings.len() as u32, KERNEL_BINDINGS[kernel_id]);
        unsafe {
            let ai = VkDescriptorSetAllocateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                pNext: std::ptr::null(),
                descriptorPool: pool,
                descriptorSetCount: 1,
                pSetLayouts: &self.set_layouts[kernel_id],
            };
            let mut set: VkDescriptorSet = 0;
            vk_check(
                (self.fns.allocate_descriptor_sets)(self.device, &ai, &mut set),
                "AllocateDescriptorSets",
            )?;

            let infos: Vec<VkDescriptorBufferInfo> = bindings
                .iter()
                .map(|(b, off, range)| VkDescriptorBufferInfo {
                    buffer: b.buffer,
                    offset: *off,
                    range: *range,
                })
                .collect();
            let writes: Vec<VkWriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: std::ptr::null(),
                    dstSet: set,
                    dstBinding: i as u32,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pImageInfo: std::ptr::null(),
                    pBufferInfo: info,
                    pTexelBufferView: std::ptr::null(),
                })
                .collect();
            (self.fns.update_descriptor_sets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                std::ptr::null(),
            );
            Ok(set)
        }
    }

    fn cmd_dispatch<P>(
        &self,
        kernel_id: usize,
        set: VkDescriptorSet,
        params: &P,
        grid: (u32, u32, u32),
    ) {
        unsafe {
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipelines[kernel_id],
            );
            (self.fns.cmd_bind_descriptor_sets)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipe_layouts[kernel_id],
                0,
                1,
                &set,
                0,
                std::ptr::null(),
            );
            (self.fns.cmd_push_constants)(
                self.cmd_buf,
                self.pipe_layouts[kernel_id],
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<P>() as u32,
                (params as *const P) as *const c_void,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, grid.0, grid.1, grid.2);
            let barrier = VkMemoryBarrier {
                sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                pNext: std::ptr::null(),
                srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
        }
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.queue_wait_idle)(self.queue);
            for k in 0..NUM_KERNELS {
                if self.pipelines[k] != 0 {
                    (self.fns.destroy_pipeline)(self.device, self.pipelines[k], std::ptr::null());
                }
                if self.pipe_layouts[k] != 0 {
                    (self.fns.destroy_pipeline_layout)(
                        self.device,
                        self.pipe_layouts[k],
                        std::ptr::null(),
                    );
                }
                if self.set_layouts[k] != 0 {
                    (self.fns.destroy_descriptor_set_layout)(
                        self.device,
                        self.set_layouts[k],
                        std::ptr::null(),
                    );
                }
            }
            if self.fence != 0 {
                (self.fns.destroy_fence)(self.device, self.fence, std::ptr::null());
            }
            if self.cmd_pool != 0 {
                (self.fns.destroy_command_pool)(self.device, self.cmd_pool, std::ptr::null());
            }
            (self.fns.destroy_device)(self.device, std::ptr::null());
            (self.destroy_instance)(self.instance, std::ptr::null());
        }
    }
}

struct LayerOffsets {
    norm_attn_f32: u64,
    norm_attn_len: u64,
    wqkv_f16: u64,
    wqkv_len: u64,
    wo_f16: u64,
    wo_len: u64,
    norm_ffn_f32: u64,
    norm_ffn_len: u64,
    wgu_f16: u64,
    wgu_len: u64,
    down_f16: u64,
    down_len: u64,
}

struct LayerSets {
    norm_attn: VkDescriptorSet,
    wqkv: VkDescriptorSet,
    rope: VkDescriptorSet,
    attn: VkDescriptorSet,
    wo: VkDescriptorSet,
    norm_ffn: VkDescriptorSet,
    wgu: VkDescriptorSet,
    geglu: VkDescriptorSet,
    down: VkDescriptorSet,
}

struct VkWorkspace {
    cap_tokens: usize,
    cap_batch: usize,
    doc_of_tok_host: Vec<u32>,
    ids: VkBuf,
    pos: VkBuf,
    cu_seqlens: VkBuf,
    doc_of_tok: VkBuf,
    emb_f16: VkBuf,
    h_f32: VkBuf,
    xn_f16: VkBuf,
    xn_f32: VkBuf,
    proj_f32: VkBuf,
    big_f32: VkBuf,
    q_hm: VkBuf,
    k_hm: VkBuf,
    v_hm: VkBuf,
    o_f16: VkBuf,
    gate_f16: VkBuf,
    out_f32: VkBuf,
    desc_pool: VkDescriptorPool,
    set_embed: VkDescriptorSet,
    set_in_proj: VkDescriptorSet,
    layer_sets: Vec<LayerSets>,
    set_final_norm: VkDescriptorSet,
    set_pool: VkDescriptorSet,
    set_rerank: Option<VkDescriptorSet>,
}

struct StaticWeightsMeta {
    embed: (u64, u64),
    in_proj: (u64, u64),
    layers: Vec<LayerOffsets>,
    final_norm: (u64, u64),
    rerank_w: Option<(u64, u64)>,
    rope_local_cos: (u64, u64),
    rope_local_sin: (u64, u64),
    rope_global_cos: (u64, u64),
    rope_global_sin: (u64, u64),
}

impl VkWorkspace {
    fn new(
        ctx: &VkContext,
        cfg: &ModelConfig,
        w16: &VkBuf,
        w32: &VkBuf,
        meta: &StaticWeightsMeta,
        t: usize,
        b: usize,
    ) -> Result<Self, String> {
        let t = t.max(1);
        let b = b.max(1);
        let (e, hs, ffn) = (cfg.e_dim, cfg.hidden_size, cfg.ffn_size);
        let big_w = (2 * ffn).max(3 * hs);
        let ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        let ssbo_src = ssbo | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        let ids = ctx.alloc_buf(t * 4, ssbo, true)?;
        let pos = ctx.alloc_buf(t * 4, ssbo, true)?;
        let cu_seqlens = ctx.alloc_buf((b + 1) * 4, ssbo, true)?;
        let doc_of_tok = ctx.alloc_buf(t * 4, ssbo, true)?;
        let emb_f16 = ctx.alloc_buf(t * e * 2, ssbo, false)?;
        let h_f32 = ctx.alloc_buf(t * hs * 4, ssbo, false)?;
        let xn_f16 = ctx.alloc_buf(t * hs * 2, ssbo, false)?;
        // `xn_f32` host-visible quando UMA ou TRANSFER_SRC para `hidden()`
        let xn_f32 = ctx.alloc_buf(t * hs * 4, ssbo_src, true)?;
        let proj_f32 = ctx.alloc_buf(t * hs * 4, ssbo, false)?;
        let big_f32 = ctx.alloc_buf(t * big_w * 4, ssbo, false)?;
        let q_hm = ctx.alloc_buf(t * hs * 2, ssbo, false)?;
        let k_hm = ctx.alloc_buf(t * hs * 2, ssbo, false)?;
        let v_hm = ctx.alloc_buf(t * hs * 2, ssbo, false)?;
        let o_f16 = ctx.alloc_buf(t * hs * 2, ssbo, false)?;
        let gate_f16 = ctx.alloc_buf(t * ffn * 2, ssbo, false)?;
        let out_f32 = ctx.alloc_buf(b * hs * 4, ssbo, true)?;

        let max_sets = (cfg.num_layers * 9 + 8) as u32;
        let pool_size = VkDescriptorPoolSize {
            r#type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: max_sets * 7,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            maxSets: max_sets,
            poolSizeCount: 1,
            pPoolSizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        unsafe {
            vk_check(
                (ctx.fns.create_descriptor_pool)(
                    ctx.device,
                    &dp_ci,
                    std::ptr::null(),
                    &mut desc_pool,
                ),
                "CreateDescriptorPool",
            )?;
        }

        fn full(buf: &VkBuf) -> (&VkBuf, u64, u64) {
            (buf, 0u64, buf.size as u64)
        }
        let set_embed = ctx.alloc_and_write_set(
            desc_pool,
            K_EMBED_LOOKUP,
            &[
                (w16, meta.embed.0, meta.embed.1),
                full(&ids),
                full(&emb_f16),
            ],
        )?;
        let set_in_proj = ctx.alloc_and_write_set(
            desc_pool,
            K_GEMM_F16_F32,
            &[
                full(&emb_f16),
                (w16, meta.in_proj.0, meta.in_proj.1),
                full(&h_f32),
            ],
        )?;

        let mut layer_sets = Vec::with_capacity(cfg.num_layers);
        for (i, lo) in meta.layers.iter().enumerate() {
            let (cos_span, sin_span) = if cfg.is_global_layer(i) {
                (meta.rope_global_cos, meta.rope_global_sin)
            } else {
                (meta.rope_local_cos, meta.rope_local_sin)
            };
            layer_sets.push(LayerSets {
                norm_attn: ctx.alloc_and_write_set(
                    desc_pool,
                    K_ADD_RMS_NORM_F16,
                    &[
                        full(&h_f32),
                        full(&proj_f32),
                        (w32, lo.norm_attn_f32, lo.norm_attn_len),
                        full(&xn_f16),
                    ],
                )?,
                wqkv: ctx.alloc_and_write_set(
                    desc_pool,
                    K_GEMM_F16_F32,
                    &[
                        full(&xn_f16),
                        (w16, lo.wqkv_f16, lo.wqkv_len),
                        full(&big_f32),
                    ],
                )?,
                rope: ctx.alloc_and_write_set(
                    desc_pool,
                    K_ROPE_QKV_HM,
                    &[
                        full(&big_f32),
                        full(&pos),
                        (w32, cos_span.0, cos_span.1),
                        (w32, sin_span.0, sin_span.1),
                        full(&q_hm),
                        full(&k_hm),
                        full(&v_hm),
                    ],
                )?,
                attn: ctx.alloc_and_write_set(
                    desc_pool,
                    K_ATTENTION_FLASH,
                    &[
                        full(&q_hm),
                        full(&k_hm),
                        full(&v_hm),
                        full(&cu_seqlens),
                        full(&doc_of_tok),
                        full(&o_f16),
                    ],
                )?,
                wo: ctx.alloc_and_write_set(
                    desc_pool,
                    K_GEMM_F16_F32,
                    &[full(&o_f16), (w16, lo.wo_f16, lo.wo_len), full(&proj_f32)],
                )?,
                norm_ffn: ctx.alloc_and_write_set(
                    desc_pool,
                    K_ADD_RMS_NORM_F16,
                    &[
                        full(&h_f32),
                        full(&proj_f32),
                        (w32, lo.norm_ffn_f32, lo.norm_ffn_len),
                        full(&xn_f16),
                    ],
                )?,
                wgu: ctx.alloc_and_write_set(
                    desc_pool,
                    K_GEMM_F16_F32,
                    &[full(&xn_f16), (w16, lo.wgu_f16, lo.wgu_len), full(&big_f32)],
                )?,
                geglu: ctx.alloc_and_write_set(
                    desc_pool,
                    K_GEGLU_F16,
                    &[full(&big_f32), full(&gate_f16)],
                )?,
                down: ctx.alloc_and_write_set(
                    desc_pool,
                    K_GEMM_F16_F32,
                    &[
                        full(&gate_f16),
                        (w16, lo.down_f16, lo.down_len),
                        full(&proj_f32),
                    ],
                )?,
            });
        }

        let set_final_norm = ctx.alloc_and_write_set(
            desc_pool,
            K_ADD_RMS_NORM_F32,
            &[
                full(&h_f32),
                full(&proj_f32),
                (w32, meta.final_norm.0, meta.final_norm.1),
                full(&xn_f32),
            ],
        )?;
        let set_pool = ctx.alloc_and_write_set(
            desc_pool,
            K_POOL_MEAN_L2,
            &[full(&xn_f32), full(&cu_seqlens), full(&out_f32)],
        )?;
        let set_rerank = match meta.rerank_w {
            Some((off, len)) => Some(ctx.alloc_and_write_set(
                desc_pool,
                K_RERANK_HEAD,
                &[
                    full(&xn_f32),
                    full(&cu_seqlens),
                    (w32, off, len),
                    full(&out_f32),
                ],
            )?),
            None => None,
        };

        Ok(Self {
            cap_tokens: t,
            cap_batch: b,
            doc_of_tok_host: Vec::with_capacity(t),
            ids,
            pos,
            cu_seqlens,
            doc_of_tok,
            emb_f16,
            h_f32,
            xn_f16,
            xn_f32,
            proj_f32,
            big_f32,
            q_hm,
            k_hm,
            v_hm,
            o_f16,
            gate_f16,
            out_f32,
            desc_pool,
            set_embed,
            set_in_proj,
            layer_sets,
            set_final_norm,
            set_pool,
            set_rerank,
        })
    }

    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            if self.desc_pool != 0 {
                (ctx.fns.destroy_descriptor_pool)(ctx.device, self.desc_pool, std::ptr::null());
                self.desc_pool = 0;
            }
        }
        for b in [
            &mut self.ids,
            &mut self.pos,
            &mut self.cu_seqlens,
            &mut self.doc_of_tok,
            &mut self.emb_f16,
            &mut self.h_f32,
            &mut self.xn_f16,
            &mut self.xn_f32,
            &mut self.proj_f32,
            &mut self.big_f32,
            &mut self.q_hm,
            &mut self.k_hm,
            &mut self.v_hm,
            &mut self.o_f16,
            &mut self.gate_f16,
            &mut self.out_f32,
        ] {
            ctx.free_buf(b);
        }
    }
}

pub struct VulkanEncoder {
    pub cfg: ModelConfig,
    ctx: VkContext,
    weights_f16: VkBuf,
    weights_f32: VkBuf,
    meta: StaticWeightsMeta,
    rerank_bias: f32,
    ws: Mutex<VkWorkspace>,
}

impl Drop for VulkanEncoder {
    fn drop(&mut self) {
        if let Ok(mut ws) = self.ws.lock() {
            ws.destroy(&self.ctx);
        }
        self.ctx.free_buf(&mut self.weights_f16);
        self.ctx.free_buf(&mut self.weights_f32);
    }
}

fn tensor_as_f16<'a>(w: &'a Weights, name: &str) -> Result<&'a [u16], String> {
    match w.tensor(name) {
        WeightTensor::F16(m) => Ok(&m.data),
        _ => Err(format!("Vulkan requer peso `{name}` em F16")),
    }
}

fn push_aligned_u16(dst: &mut Vec<u8>, data: &[u16]) -> (u64, u64) {
    let off = dst.len() as u64;
    let bytes = std::mem::size_of_val(data);
    // SAFETY: slice de `u16` little-endian.
    let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
    dst.extend_from_slice(raw);
    let pad = align_up(dst.len(), ALIGN_BYTES) - dst.len();
    dst.resize(dst.len() + pad, 0);
    (off, bytes as u64)
}

fn push_aligned_f32(dst: &mut Vec<u8>, data: &[f32]) -> (u64, u64) {
    let off = dst.len() as u64;
    let bytes = std::mem::size_of_val(data);
    // SAFETY: slice de `f32` little-endian.
    let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
    dst.extend_from_slice(raw);
    let pad = align_up(dst.len(), ALIGN_BYTES) - dst.len();
    dst.resize(dst.len() + pad, 0);
    (off, bytes as u64)
}

impl VulkanEncoder {
    pub fn from_weights(cfg: ModelConfig, w: &Weights) -> Result<Self, String> {
        if cfg.head_dim() != 64 {
            return Err(format!(
                "backend Vulkan espera head_dim=64 (modelo tem {})",
                cfg.head_dim()
            ));
        }
        if !cfg.hidden_size.is_multiple_of(32)
            || !cfg.ffn_size.is_multiple_of(32)
            || !cfg.e_dim.is_multiple_of(32)
        {
            return Err("backend Vulkan requer E, H e FFN multiplos de 32".into());
        }

        let ctx = VkContext::new()?;
        let global_theta = if cfg.phase_long {
            cfg.rope_base_global
        } else {
            cfg.rope_base
        };
        let rope_local = Rope::new(cfg.max_seq_len, cfg.head_dim(), f64::from(cfg.rope_base));
        let rope_global = Rope::new(cfg.max_seq_len, cfg.head_dim(), f64::from(global_theta));

        let mut raw16 = Vec::new();
        let mut raw32 = Vec::new();
        let embed = push_aligned_u16(&mut raw16, tensor_as_f16(w, "embed.weight")?);
        let in_proj = push_aligned_u16(&mut raw16, tensor_as_f16(w, "in_proj.weight")?);

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let na = push_aligned_f32(&mut raw32, w.get(&format!("layers.{i}.norm_attn.weight")));
            let wqkv = push_aligned_u16(
                &mut raw16,
                tensor_as_f16(w, &format!("layers.{i}.attn.wqkv.weight"))?,
            );
            let wo = push_aligned_u16(
                &mut raw16,
                tensor_as_f16(w, &format!("layers.{i}.attn.wo.weight"))?,
            );
            let nf = push_aligned_f32(&mut raw32, w.get(&format!("layers.{i}.norm_ffn.weight")));
            let wgu = push_aligned_u16(
                &mut raw16,
                tensor_as_f16(w, &format!("layers.{i}.ffn.wgu.weight"))?,
            );
            let down = push_aligned_u16(
                &mut raw16,
                tensor_as_f16(w, &format!("layers.{i}.ffn.down.weight"))?,
            );
            layers.push(LayerOffsets {
                norm_attn_f32: na.0,
                norm_attn_len: na.1,
                wqkv_f16: wqkv.0,
                wqkv_len: wqkv.1,
                wo_f16: wo.0,
                wo_len: wo.1,
                norm_ffn_f32: nf.0,
                norm_ffn_len: nf.1,
                wgu_f16: wgu.0,
                wgu_len: wgu.1,
                down_f16: down.0,
                down_len: down.1,
            });
        }

        let final_norm = push_aligned_f32(&mut raw32, w.get("final_norm.weight"));
        let (rerank_w, rerank_bias) = if cfg.mode == ModelMode::Reranker {
            let rw = push_aligned_f32(&mut raw32, w.get("rerank_head.weight"));
            (Some(rw), w.get("rerank_head.bias")[0])
        } else {
            (None, 0.0)
        };
        let rope_local_cos = push_aligned_f32(&mut raw32, &rope_local.cos);
        let rope_local_sin = push_aligned_f32(&mut raw32, &rope_local.sin);
        let rope_global_cos = push_aligned_f32(&mut raw32, &rope_global.cos);
        let rope_global_sin = push_aligned_f32(&mut raw32, &rope_global.sin);

        let weights_f16 = ctx.upload_device_buf(&raw16)?;
        drop(raw16);
        let weights_f32 = ctx.upload_device_buf(&raw32)?;
        drop(raw32);

        let meta = StaticWeightsMeta {
            embed,
            in_proj,
            layers,
            final_norm,
            rerank_w,
            rope_local_cos,
            rope_local_sin,
            rope_global_cos,
            rope_global_sin,
        };
        let ws = VkWorkspace::new(&ctx, &cfg, &weights_f16, &weights_f32, &meta, 1024, 32)?;

        Ok(Self {
            cfg,
            ctx,
            weights_f16,
            weights_f32,
            meta,
            rerank_bias,
            ws: Mutex::new(ws),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.name
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights_f16.size + self.weights_f32.size
    }

    fn ensure_ws(&self, ws: &mut VkWorkspace, t: usize, b: usize) -> Result<(), String> {
        if t <= ws.cap_tokens && b <= ws.cap_batch {
            return Ok(());
        }
        let new_t = t.max(ws.cap_tokens);
        let new_b = b.max(ws.cap_batch);
        let next = VkWorkspace::new(
            &self.ctx,
            &self.cfg,
            &self.weights_f16,
            &self.weights_f32,
            &self.meta,
            new_t,
            new_b,
        )?;
        ws.destroy(&self.ctx);
        *ws = next;
        Ok(())
    }

    fn begin_and_record_backbone(
        &self,
        ws: &mut VkWorkspace,
        b: &PackedBatch,
    ) -> Result<(), String> {
        let t = b.flat_ids.len();
        let c = &self.cfg;
        let (e, hs, ffn) = (c.e_dim as u32, c.hidden_size as u32, c.ffn_size as u32);
        let tu = t as u32;

        ws.doc_of_tok_host.clear();
        ws.doc_of_tok_host.reserve(t);
        for (doc_idx, win) in b.cu_seqlens.windows(2).enumerate() {
            let len = (win[1] - win[0]) as usize;
            ws.doc_of_tok_host
                .extend(std::iter::repeat_n(doc_idx as u32, len));
        }
        ws.ids.write_slice(0, &b.flat_ids);
        ws.pos.write_slice(0, &b.pos);
        ws.cu_seqlens.write_slice(0, &b.cu_seqlens);
        ws.doc_of_tok.write_slice(0, &ws.doc_of_tok_host);

        unsafe {
            vk_check(
                (self.ctx.fns.reset_command_buffer)(self.ctx.cmd_buf, 0),
                "ResetCommandBuffer",
            )?;
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: std::ptr::null(),
            };
            vk_check(
                (self.ctx.fns.begin_command_buffer)(self.ctx.cmd_buf, &bi),
                "BeginCommandBuffer",
            )?;
        }

        // Embedding lookup + in_proj
        self.ctx.cmd_dispatch(
            K_EMBED_LOOKUP,
            ws.set_embed,
            &EmbedParams { t: tu, e },
            ((tu * (e / 2)).div_ceil(256), 1, 1),
        );
        self.ctx.cmd_dispatch(
            K_GEMM_F16_F32,
            ws.set_in_proj,
            &GemmParams { m: tu, n: hs, k: e },
            (hs.div_ceil(64), tu.div_ceil(64), 1),
        );

        let half_w = (c.window / 2) as u32;
        let scale = 1.0f32 / (c.head_dim() as f32).sqrt();
        let rope_threads = tu * (c.num_heads as u32) * (c.head_dim() as u32 / 4);
        let geglu_threads = tu * (ffn / 2);

        for (i, ls) in ws.layer_sets.iter().enumerate() {
            let hw = if c.is_global_layer(i) { 0u32 } else { half_w };

            self.ctx.cmd_dispatch(
                K_ADD_RMS_NORM_F16,
                ls.norm_attn,
                &RmsParams {
                    t: tu,
                    h: hs,
                    eps: c.norm_eps,
                    has_proj: u32::from(i > 0),
                },
                (tu, 1, 1),
            );
            self.ctx.cmd_dispatch(
                K_GEMM_F16_F32,
                ls.wqkv,
                &GemmParams {
                    m: tu,
                    n: 3 * hs,
                    k: hs,
                },
                ((3 * hs).div_ceil(64), tu.div_ceil(64), 1),
            );
            self.ctx.cmd_dispatch(
                K_ROPE_QKV_HM,
                ls.rope,
                &RopeParams {
                    t: tu,
                    num_heads: c.num_heads as u32,
                    head_dim: c.head_dim() as u32,
                },
                (rope_threads.div_ceil(256), 1, 1),
            );
            self.ctx.cmd_dispatch(
                K_ATTENTION_FLASH,
                ls.attn,
                &AttnParams {
                    t: tu,
                    num_heads: c.num_heads as u32,
                    half_window: hw,
                    scale,
                },
                (tu.div_ceil(4), c.num_heads as u32, 1),
            );
            self.ctx.cmd_dispatch(
                K_GEMM_F16_F32,
                ls.wo,
                &GemmParams {
                    m: tu,
                    n: hs,
                    k: hs,
                },
                (hs.div_ceil(64), tu.div_ceil(64), 1),
            );
            self.ctx.cmd_dispatch(
                K_ADD_RMS_NORM_F16,
                ls.norm_ffn,
                &RmsParams {
                    t: tu,
                    h: hs,
                    eps: c.norm_eps,
                    has_proj: 1,
                },
                (tu, 1, 1),
            );
            self.ctx.cmd_dispatch(
                K_GEMM_F16_F32,
                ls.wgu,
                &GemmParams {
                    m: tu,
                    n: 2 * ffn,
                    k: hs,
                },
                ((2 * ffn).div_ceil(64), tu.div_ceil(64), 1),
            );
            self.ctx.cmd_dispatch(
                K_GEGLU_F16,
                ls.geglu,
                &GegluParams { t: tu, ffn },
                (geglu_threads.div_ceil(256), 1, 1),
            );
            self.ctx.cmd_dispatch(
                K_GEMM_F16_F32,
                ls.down,
                &GemmParams {
                    m: tu,
                    n: hs,
                    k: ffn,
                },
                (hs.div_ceil(64), tu.div_ceil(64), 1),
            );
        }

        self.ctx.cmd_dispatch(
            K_ADD_RMS_NORM_F32,
            ws.set_final_norm,
            &RmsParams {
                t: tu,
                h: hs,
                eps: c.norm_eps,
                has_proj: u32::from(c.num_layers > 0),
            },
            (tu, 1, 1),
        );
        Ok(())
    }

    pub fn hidden(&self, b: &PackedBatch) -> Result<Vec<f32>, String> {
        let t = b.flat_ids.len();
        let mut ws = self.ws.lock().unwrap();
        self.ensure_ws(&mut ws, t, b.num_sequences())?;
        self.begin_and_record_backbone(&mut ws, b)?;
        unsafe {
            vk_check(
                (self.ctx.fns.end_command_buffer)(self.ctx.cmd_buf),
                "EndCommandBuffer",
            )?;
        }
        self.ctx.submit_and_wait()?;
        Ok(ws.xn_f32.read_f32(t * self.cfg.hidden_size))
    }

    pub fn embed(&self, b: &PackedBatch, mrl_dim: Option<usize>) -> Result<Vec<f32>, String> {
        let dim = mrl_dim
            .map(|d| validate_mrl_dim(&self.cfg, d))
            .transpose()?
            .unwrap_or(self.cfg.hidden_size);
        let n_seq = b.num_sequences();
        let mut ws = self.ws.lock().unwrap();
        self.ensure_ws(&mut ws, b.flat_ids.len(), n_seq)?;
        self.begin_and_record_backbone(&mut ws, b)?;
        self.ctx.cmd_dispatch(
            K_POOL_MEAN_L2,
            ws.set_pool,
            &PoolParams {
                b: n_seq as u32,
                h: self.cfg.hidden_size as u32,
                dim: dim as u32,
            },
            (n_seq as u32, 1, 1),
        );
        unsafe {
            vk_check(
                (self.ctx.fns.end_command_buffer)(self.ctx.cmd_buf),
                "EndCommandBuffer",
            )?;
        }
        self.ctx.submit_and_wait()?;
        Ok(ws.out_f32.read_f32(n_seq * dim))
    }

    pub fn rerank(&self, b: &PackedBatch) -> Result<Vec<f32>, String> {
        let n_seq = b.num_sequences();
        let mut ws = self.ws.lock().unwrap();
        if ws.set_rerank.is_none() {
            return Err("modelo sem rerank_head (exporte com --mode reranker)".into());
        }
        self.ensure_ws(&mut ws, b.flat_ids.len(), n_seq)?;
        let set_rr = ws.set_rerank.unwrap();
        self.begin_and_record_backbone(&mut ws, b)?;
        self.ctx.cmd_dispatch(
            K_RERANK_HEAD,
            set_rr,
            &RerankParams {
                b: n_seq as u32,
                h: self.cfg.hidden_size as u32,
                bias: self.rerank_bias,
            },
            (n_seq as u32, 1, 1),
        );
        unsafe {
            vk_check(
                (self.ctx.fns.end_command_buffer)(self.ctx.cmd_buf),
                "EndCommandBuffer",
            )?;
        }
        self.ctx.submit_and_wait()?;
        Ok(ws.out_f32.read_f32(n_seq))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{f16_to_f32, f32_to_f16};

    #[test]
    fn vulkan_gemm_f16_matches_cpu_across_shapes_and_tails() {
        if !is_available() {
            return;
        }
        let ctx = VkContext::new().expect("Vulkan init");
        let pool_size = VkDescriptorPoolSize {
            r#type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 32,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            maxSets: 8,
            poolSizeCount: 1,
            pPoolSizes: &pool_size,
        };
        let mut dp = 0u64;
        unsafe {
            vk_check(
                (ctx.fns.create_descriptor_pool)(ctx.device, &dp_ci, std::ptr::null(), &mut dp),
                "CreateDescriptorPool",
            )
            .unwrap();
        }

        for (m, n, k) in [
            (1, 64, 128),
            (7, 64, 128),
            (33, 96, 128),
            (64, 128, 256),
            (77, 512, 512),
        ] {
            let a_f16: Vec<u16> = (0..m * k)
                .map(|i| f32_to_f16((((i * 37) % 101) as f32 - 50.0) * 0.02))
                .collect();
            let b_f16: Vec<u16> = (0..n * k)
                .map(|i| f32_to_f16((((i * 53) % 97) as f32 - 48.0) * 0.02))
                .collect();

            let mut ba = ctx
                .alloc_buf(m * k * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)
                .unwrap();
            let mut bb = ctx
                .alloc_buf(n * k * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)
                .unwrap();
            let mut bc = ctx
                .alloc_buf(m * n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)
                .unwrap();
            ba.write_slice(0, &a_f16);
            bb.write_slice(0, &b_f16);

            let set = ctx
                .alloc_and_write_set(
                    dp,
                    K_GEMM_F16_F32,
                    &[
                        (&ba, 0, ba.size as u64),
                        (&bb, 0, bb.size as u64),
                        (&bc, 0, bc.size as u64),
                    ],
                )
                .unwrap();

            unsafe {
                vk_check((ctx.fns.reset_command_buffer)(ctx.cmd_buf, 0), "ResetCB").unwrap();
                let bi = VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: std::ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    pInheritanceInfo: std::ptr::null(),
                };
                vk_check((ctx.fns.begin_command_buffer)(ctx.cmd_buf, &bi), "BeginCB").unwrap();
            }
            ctx.cmd_dispatch(
                K_GEMM_F16_F32,
                set,
                &GemmParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                },
                ((n as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
            );
            unsafe {
                vk_check((ctx.fns.end_command_buffer)(ctx.cmd_buf), "EndCB").unwrap();
            }
            ctx.submit_and_wait().unwrap();
            let got = bc.read_f32(m * n);

            let mut max_diff = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += f16_to_f32(a_f16[r * k + kk]) * f16_to_f32(b_f16[c * k + kk]);
                    }
                    max_diff = max_diff.max((got[r * n + c] - acc).abs());
                }
            }
            assert!(
                max_diff < 1e-3,
                "vulkan gemm ({m}x{n}x{k}) max_diff={max_diff:.3e}"
            );
            ctx.free_buf(&mut ba);
            ctx.free_buf(&mut bb);
            ctx.free_buf(&mut bc);
        }

        unsafe {
            (ctx.fns.destroy_descriptor_pool)(ctx.device, dp, std::ptr::null());
        }
    }
}
