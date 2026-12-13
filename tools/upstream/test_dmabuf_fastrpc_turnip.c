// SPDX-License-Identifier: MIT
// Build with the companion script. check.h contains only its compiled GLSL.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <misc/fastrpc.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include "check.h"

enum { BYTES = 256 * 1024, SKIP = 77 };
static const VkExternalMemoryHandleTypeFlagBits type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

static volatile sig_atomic_t interrupted;

static void request_stop(int signal_number) { interrupted = signal_number; }

static int cpu_access(int fd, uint32_t *words, unsigned round, int verify)
{
    unsigned mode = verify ? DMA_BUF_SYNC_READ : DMA_BUF_SYNC_WRITE;
    struct dma_buf_sync sync = {.flags = DMA_BUF_SYNC_START | mode};
    while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) < 0) {
        if (errno != EINTR && errno != EAGAIN) {
            perror("DMA_BUF_SYNC_START");
            return -1;
        }
    }

    unsigned bad = 0;
    for (unsigned base = 0; base < BYTES / 4; base += 256) {
        uint32_t hash = 2166136261u;
        for (unsigned j = base; j < base + 255; j++) {
            uint32_t v = j * 2654435761u + round;
            hash = (hash ^ v) * 16777619u;
            if (verify)
                bad += words[j] != ~v;
            else
                words[j] = v;
        }
        if (verify)
            bad += words[base + 255] != hash;
        else
            words[base + 255] = ~hash;
    }
    sync.flags = DMA_BUF_SYNC_END | mode;
    while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) < 0) {
        if (errno != EINTR && errno != EAGAIN) {
            perror("DMA_BUF_SYNC_END");
            return -1;
        }
    }
    if (bad)
        fprintf(stderr, "round %u: %u wrong words/checksums\n", round, bad);
    return bad ? -1 : 0;
}

#define VK(call)                                                                                        \
    do {                                                                                                \
        VkResult result = (call);                                                                       \
        if (result != VK_SUCCESS) {                                                                     \
            fprintf(stderr, "%s: VkResult %d\n", #call, result);                                        \
            goto out;                                                                                   \
        }                                                                                               \
    } while (0)
#define UNSUPPORTED(reason)                                                                             \
    do {                                                                                                \
        fprintf(stderr, "SKIP: %s\n", reason);                                                          \
        rc = SKIP;                                                                                      \
        goto out;                                                                                       \
    } while (0)
#define SYS_SKIP(reason)                                                                                \
    do {                                                                                                \
        perror(reason);                                                                                 \
        UNSUPPORTED(reason);                                                                            \
    } while (0)
#define INFO(name) .sType = VK_STRUCTURE_TYPE_##name

int main(int argc, char **argv)
{
    const char *heap = NULL;
    int gpu_only = 0, export = 0, roundtrip = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu-only"))
            gpu_only = 1;
        else if (!export && !heap && (!strcmp(argv[i], "--export") || !strcmp(argv[i], "--roundtrip"))) {
            export = 1;
            roundtrip = !strcmp(argv[i], "--roundtrip");
        } else if (!export && !heap && !strcmp(argv[i], "--heap") && i + 1 < argc)
            heap = argv[++i];
        else {
            fprintf(stderr, "usage: %s [--gpu-only] [--export | --roundtrip | --heap PATH]\n", argv[0]);
            return 2;
        }
    }

    if (!heap)
        heap = "/dev/dma_heap/system";

    struct sigaction stop = {.sa_handler = request_stop, .sa_flags = SA_RESTART};
    sigemptyset(&stop.sa_mask);
    if (sigaction(SIGINT, &stop, NULL) || sigaction(SIGTERM, &stop, NULL)) {
        perror("sigaction");
        return 1;
    }

    int rc = 1, fd = -1, rpc = -1, imported = -1, mapped = 0;
    uint32_t *words = MAP_FAILED;
    struct fastrpc_mem_map map = {0};
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkApplicationInfo app = {INFO(APPLICATION_INFO), .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici = {INFO(INSTANCE_CREATE_INFO), .pApplicationInfo = &app};
    VK(vkCreateInstance(&ici, NULL, &instance));
    uint32_t count = 16;
    VkPhysicalDevice devices[16];
    VK(vkEnumeratePhysicalDevices(instance, &count, devices));
    for (unsigned i = 0; i < count; i++) {
        VkPhysicalDeviceDriverProperties driver = {INFO(PHYSICAL_DEVICE_DRIVER_PROPERTIES)};
        VkPhysicalDeviceProperties2 props = {INFO(PHYSICAL_DEVICE_PROPERTIES_2), .pNext = &driver};
        vkGetPhysicalDeviceProperties2(devices[i], &props);
        if (props.properties.apiVersion < VK_API_VERSION_1_2 ||
            (!gpu_only && driver.driverID != VK_DRIVER_ID_MESA_TURNIP))
            continue;
        pd = devices[i];
        printf("GPU %s (%s), %s\n", props.properties.deviceName, driver.driverName,
               roundtrip ? "Vulkan export + reimport" : export ? "Vulkan export" : heap);
        break;
    }
    if (!pd)
        UNSUPPORTED("no matching Vulkan 1.2 device (default requires Turnip)");

    VkPhysicalDeviceExternalBufferInfo query = {INFO(PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO),
                                                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                .handleType = type};
    VkExternalBufferProperties props = {INFO(EXTERNAL_BUFFER_PROPERTIES)};
    vkGetPhysicalDeviceExternalBufferProperties(pd, &query, &props);
    VkExternalMemoryProperties caps = props.externalMemoryProperties;
    VkExternalMemoryFeatureFlags required = 0;
    if (export)
        required |= VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    if (!export || roundtrip)
        required |= VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    if (!(caps.compatibleHandleTypes & type) || (caps.externalMemoryFeatures & required) != required)
        UNSUPPORTED("DMA-BUF storage buffer handle");

    VkQueueFamilyProperties queues[32];
    count = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, queues);
    uint32_t q = 0;
    while (q < count && !(queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT))
        q++;
    if (q == count)
        UNSUPPORTED("compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo qci = {INFO(DEVICE_QUEUE_CREATE_INFO), .queueFamilyIndex = q,
                                   .queueCount = 1, .pQueuePriorities = &priority};
    const char *extensions[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
                                VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {INFO(DEVICE_CREATE_INFO), .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &qci, .enabledExtensionCount = 3,
                              .ppEnabledExtensionNames = extensions};
    VkResult created = vkCreateDevice(pd, &dci, NULL, &dev);
    if (created != VK_SUCCESS)
        dev = VK_NULL_HANDLE;
    if (created == VK_ERROR_EXTENSION_NOT_PRESENT)
        UNSUPPORTED("external memory FD, DMA-BUF or foreign queue extension");
    VK(created);
    VkQueue queue;
    vkGetDeviceQueue(dev, q, 0, &queue);

    VkExternalMemoryBufferCreateInfo ext = {INFO(EXTERNAL_MEMORY_BUFFER_CREATE_INFO),
                                            .handleTypes = type};
    VkBufferCreateInfo bci = {INFO(BUFFER_CREATE_INFO), .pNext = &ext, .size = BYTES,
                              .usage = query.usage};
    VK(vkCreateBuffer(dev, &bci, NULL, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buffer, &req);
    if (req.size != BYTES)
        UNSUPPORTED("allocation requires padding");
    // Always dedicate, including when required by the handle type. Offset zero is aligned.
    VkMemoryDedicatedAllocateInfo dedicated = {INFO(MEMORY_DEDICATED_ALLOCATE_INFO), .buffer = buffer};
    VkImportMemoryFdInfoKHR in = {INFO(IMPORT_MEMORY_FD_INFO_KHR), .pNext = &dedicated,
                                  .handleType = type};
    VkExportMemoryAllocateInfo ex = {INFO(EXPORT_MEMORY_ALLOCATE_INFO), .pNext = &dedicated,
                                     .handleTypes = type};
    uint32_t bits = req.memoryTypeBits;
    if (!export) {
        // The heap only handles allocation requests. The returned DMA-BUF needs write access.
        int h = open(heap, O_RDONLY | O_CLOEXEC);
        if (h < 0)
            SYS_SKIP("open heap");
        struct dma_heap_allocation_data alloc = {.len = BYTES, .fd_flags = O_RDWR | O_CLOEXEC};
        int status = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &alloc);
        close(h);
        if (status < 0)
            SYS_SKIP("DMA_HEAP_IOCTL_ALLOC");
        fd = alloc.fd;
        PFN_vkGetMemoryFdPropertiesKHR get_props =
            (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
        if (!get_props)
            UNSUPPORTED("vkGetMemoryFdPropertiesKHR");
        VkMemoryFdPropertiesKHR fp = {INFO(MEMORY_FD_PROPERTIES_KHR)};
        VK(get_props(dev, type, fd, &fp));
        bits &= fp.memoryTypeBits;
    }
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t mt = 0;
    while (mt < mp.memoryTypeCount && (!(bits & (1u << mt)) || !(mp.memoryTypes[mt].propertyFlags &
                                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)))
        mt++;
    if (mt == mp.memoryTypeCount)
        UNSUPPORTED("compatible host-visible memory type");
    VkMemoryAllocateInfo mai = {INFO(MEMORY_ALLOCATE_INFO), .memoryTypeIndex = mt,
                                .allocationSize = req.size, .pNext = &ex};
    if (export) {
        PFN_vkGetMemoryFdKHR get_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR");
        if (!get_fd)
            UNSUPPORTED("vkGetMemoryFdKHR");
        VK(vkAllocateMemory(dev, &mai, NULL, &memory));
        VK(vkBindBufferMemory(dev, buffer, memory, 0));
        VkMemoryGetFdInfoKHR gi = {INFO(MEMORY_GET_FD_INFO_KHR), .memory = memory, .handleType = type};
        VK(get_fd(dev, &gi, &fd));
        if (roundtrip) {
            // Only the DMA-BUF FD keeps this allocation alive. Recreate the dedicated
            // buffer identically and use the original Vulkan memory type on import.
            vkDestroyBuffer(dev, buffer, NULL);
            buffer = VK_NULL_HANDLE;
            vkFreeMemory(dev, memory, NULL);
            memory = VK_NULL_HANDLE;
            VK(vkCreateBuffer(dev, &bci, NULL, &buffer));
            dedicated.buffer = buffer;
        }
    }
    if (!export || roundtrip) {
        imported = fcntl(fd, F_DUPFD_CLOEXEC, 3);
        if (imported < 0) {
            perror("duplicate DMA-BUF");
            goto out;
        }
        in.fd = imported;
        mai.pNext = &in;
        VkResult allocated = vkAllocateMemory(dev, &mai, NULL, &memory);
        if (allocated != VK_SUCCESS)
            memory = VK_NULL_HANDLE;
        if (allocated == VK_ERROR_INVALID_EXTERNAL_HANDLE)
            UNSUPPORTED("driver rejected DMA-BUF import");
        VK(allocated);
        imported = -1; // Vulkan owns the duplicate only on success.
        VK(vkBindBufferMemory(dev, buffer, memory, 0));
    }
    struct stat st;
    if (fstat(fd, &st)) {
        perror("fstat DMA-BUF");
        goto out;
    }
    printf("DMA-BUF inode=%ju bytes=%u memoryType=%u pid=%ld\n", (uintmax_t)st.st_ino,
           (unsigned)BYTES, mt, (long)getpid());
    words = mmap(NULL, BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (words == MAP_FAILED)
        SYS_SKIP("mmap DMA-BUF");
    if (interrupted)
        goto out;
    if (!gpu_only) {
        rpc = open("/dev/fastrpc-cdsp", O_RDWR | O_CLOEXEC);
        if (rpc < 0)
            SYS_SKIP("open fastrpc-cdsp");
        if (ioctl(rpc, FASTRPC_IOCTL_INIT_ATTACH, 0) < 0)
            SYS_SKIP("FASTRPC_IOCTL_INIT_ATTACH");
        map.fd = fd;
        map.flags = FASTRPC_MAP_STATIC;
        map.vaddrin = (uintptr_t)words;
        map.length = BYTES;
        if (ioctl(rpc, FASTRPC_IOCTL_MEM_MAP, &map) < 0)
            SYS_SKIP("FASTRPC_IOCTL_MEM_MAP");
        mapped = 1;
        if (!map.vaddrout)
            UNSUPPORTED("no CDSP address");
        puts("FastRPC mapping established (no DSP kernel invoked)");
    }

    VkDescriptorSetLayoutBinding binding = {.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                            .descriptorCount = 1,
                                            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo sl = {INFO(DESCRIPTOR_SET_LAYOUT_CREATE_INFO), .bindingCount = 1,
                                          .pBindings = &binding};
    VK(vkCreateDescriptorSetLayout(dev, &sl, NULL, &set_layout));
    VkDescriptorPoolSize size = {binding.descriptorType, 1};
    VkDescriptorPoolCreateInfo dp = {INFO(DESCRIPTOR_POOL_CREATE_INFO), .maxSets = 1, .poolSizeCount = 1,
                                     .pPoolSizes = &size};
    VK(vkCreateDescriptorPool(dev, &dp, NULL, &descriptors));
    VkDescriptorSetAllocateInfo ds = {INFO(DESCRIPTOR_SET_ALLOCATE_INFO), .descriptorPool = descriptors,
                                      .descriptorSetCount = 1, .pSetLayouts = &set_layout};
    VkDescriptorSet set;
    VK(vkAllocateDescriptorSets(dev, &ds, &set));
    VkDescriptorBufferInfo db = {buffer, 0, BYTES};
    VkWriteDescriptorSet write = {INFO(WRITE_DESCRIPTOR_SET), .dstSet = set, .descriptorCount = 1,
                                  .descriptorType = binding.descriptorType, .pBufferInfo = &db};
    vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
    VkPipelineLayoutCreateInfo pl = {INFO(PIPELINE_LAYOUT_CREATE_INFO), .setLayoutCount = 1,
                                     .pSetLayouts = &set_layout};
    VK(vkCreatePipelineLayout(dev, &pl, NULL, &layout));
    VkShaderModuleCreateInfo sm = {INFO(SHADER_MODULE_CREATE_INFO), .codeSize = sizeof(check_spv),
                                   .pCode = check_spv};
    VK(vkCreateShaderModule(dev, &sm, NULL, &shader));
    VkComputePipelineCreateInfo pc = {INFO(COMPUTE_PIPELINE_CREATE_INFO), .layout = layout,
                                      .stage = {INFO(PIPELINE_SHADER_STAGE_CREATE_INFO),
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader,
                                                .pName = "main"}};
    VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, NULL, &pipeline));
    VkCommandPoolCreateInfo cp = {INFO(COMMAND_POOL_CREATE_INFO), .queueFamilyIndex = q};
    VK(vkCreateCommandPool(dev, &cp, NULL, &pool));
    VkCommandBufferAllocateInfo ca = {INFO(COMMAND_BUFFER_ALLOCATE_INFO), .commandPool = pool,
                                      .commandBufferCount = 1, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY};
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &ca, &cmd));
    VkCommandBufferBeginInfo begin = {INFO(COMMAND_BUFFER_BEGIN_INFO)};
    VK(vkBeginCommandBuffer(cmd, &begin));
    VkBufferMemoryBarrier barrier = {INFO(BUFFER_MEMORY_BARRIER),
                                     .buffer = buffer,
                                     .size = BYTES,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
                                     .dstQueueFamilyIndex = q,
                                     .dstAccessMask =
                                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, NULL, 1, &barrier, 0, NULL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cmd, BYTES / (1024 * 64), 1, 1);
    barrier.srcQueueFamilyIndex = q;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = 0;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, NULL, 1, &barrier, 0, NULL);
    VK(vkEndCommandBuffer(cmd));
    VkFenceCreateInfo fc = {INFO(FENCE_CREATE_INFO)};
    VK(vkCreateFence(dev, &fc, NULL, &fence));
    VkSubmitInfo submit = {INFO(SUBMIT_INFO), .commandBufferCount = 1, .pCommandBuffers = &cmd};
    for (unsigned round = 0; round < 8; round++) {
        if (interrupted || cpu_access(fd, words, round, 0))
            goto out;
        VK(vkResetFences(dev, 1, &fence));
        VK(vkQueueSubmit(queue, 1, &submit, fence));
        VkResult done = vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ULL);
        if (done != VK_SUCCESS) {
            fprintf(stderr, "fence failed (%d), draining before teardown\n", done);
            vkDeviceWaitIdle(dev);
            goto out;
        }
        if (cpu_access(fd, words, round, 1))
            goto out;
    }
    rc = 0;
out:
    if (mapped) {
        struct fastrpc_mem_unmap unmap = {.fd = fd, .vaddr = map.vaddrout, .length = BYTES};
        if (ioctl(rpc, FASTRPC_IOCTL_MEM_UNMAP, &unmap) < 0) {
            perror("FASTRPC_IOCTL_MEM_UNMAP");
            rc = 1;
        }
    }
    if (rpc >= 0)
        close(rpc);
    if (words != MAP_FAILED)
        munmap(words, BYTES);
    if (imported >= 0)
        close(imported);
    if (fd >= 0)
        close(fd);
    if (dev) {
        vkDestroyFence(dev, fence, NULL);
        vkDestroyCommandPool(dev, pool, NULL);
        vkDestroyPipeline(dev, pipeline, NULL);
        vkDestroyShaderModule(dev, shader, NULL);
        vkDestroyPipelineLayout(dev, layout, NULL);
        vkDestroyDescriptorPool(dev, descriptors, NULL);
        vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
        vkDestroyBuffer(dev, buffer, NULL);
        vkFreeMemory(dev, memory, NULL);
        vkDestroyDevice(dev, NULL);
    }
    vkDestroyInstance(instance, NULL);
    if (interrupted)
        return 128 + interrupted;
    if (!rc)
        printf("PASS: 8 x 256 CPU/GPU tile checksums, no staging buffer; FastRPC %s; kernel bounce "
               "unverified\n",
               mapped ? "map/unmap passed" : "not tested");
    return rc;
}
