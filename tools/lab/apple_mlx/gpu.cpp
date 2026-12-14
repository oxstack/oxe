#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include <vulkan/vulkan.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    VkResult rc = (expr);                                                      \
    if (rc != VK_SUCCESS) {                                                    \
      fprintf(stderr, "%s: %d\n", #expr, rc);                                  \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  const int m = atoi(argv[1]), bits = atoi(argv[2]);
  if ((m != 1 && m != 1024 && m != 2048 && m != 4096) ||
      (bits != 4 && bits != 8))
    return 1;
  int k = m == 1 ? 2048 : 4608, n = m == 1 ? 32768 : 1024;
  int block = bits == 4 ? 144 : 34, width = bits == 4 ? 256 : 32;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ic.pApplicationInfo = &app;
  VkInstance inst;
  CHECK(vkCreateInstance(&ic, nullptr, &inst));
  uint32_t count = 0;
  CHECK(vkEnumeratePhysicalDevices(inst, &count, nullptr));
  if (count != 1)
    return 1;
  VkPhysicalDevice p;
  CHECK(vkEnumeratePhysicalDevices(inst, &count, &p));
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(p, &props);
  if (!strstr(props.deviceName, "Apple M2") ||
      props.limits.maxStorageBufferRange < 71303168)
    return 1;
  auto enumerate = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
      vkGetInstanceProcAddr(
          inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
  if (!enumerate)
    return 1;
  CHECK(enumerate(p, &count, nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> shapes(
      count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  CHECK(enumerate(p, &count, shapes.data()));
  bool supported = false;
  for (auto s : shapes)
    if (s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
        s.scope == VK_SCOPE_SUBGROUP_KHR &&
        s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && s.BType == s.AType &&
        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && s.ResultType == s.CType)
      supported = true;
  if (!supported)
    return 1;
  VkPhysicalDeviceSubgroupProperties sg{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceProperties2 prop{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
  vkGetPhysicalDeviceProperties2(p, &prop);
  if (sg.subgroupSize != 32)
    return 1;
  float priority = 1;
  VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qc.queueCount = 1;
  qc.pQueuePriorities = &priority;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  coop.cooperativeMatrix = true;
  VkPhysicalDeviceVulkan12Features f12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &coop};
  f12.storageBuffer8BitAccess = f12.shaderFloat16 = f12.shaderInt8 = true;
  VkPhysicalDeviceVulkan11Features f11{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  f11.storageBuffer16BitAccess = true;
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f11};
  const char *ext = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
  dc.enabledExtensionCount = 1;
  dc.ppEnabledExtensionNames = &ext;
  dc.queueCreateInfoCount = 1;
  dc.pQueueCreateInfos = &qc;
  VkDevice dev;
  CHECK(vkCreateDevice(p, &dc, nullptr, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, 0, 0, &queue);
  VkPhysicalDeviceMemoryProperties mem;
  vkGetPhysicalDeviceMemoryProperties(p, &mem);
  VkDeviceSize sizes[] = {size_t(n * k / width * block), size_t(m * k * 2),
                          size_t(m * n * 4)};
  VkDescriptorSetLayoutBinding bindings[3];
  VkDescriptorBufferInfo buffers[3];
  VkDeviceMemory allocations[3];
  void *mapped[3];
  for (uint32_t i = 0; i < 3; i++) {
    bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bc.size = sizes[i];
    bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buf;
    CHECK(vkCreateBuffer(dev, &bc, nullptr, &buf));
    buffers[i] = {buf, 0, sizes[i]};
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    unsigned flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    unsigned j = 0;
    for (; j < mem.memoryTypeCount; j++)
      if ((req.memoryTypeBits & (1u << j)) &&
          (mem.memoryTypes[j].propertyFlags & flags) == flags)
        break;
    if (j == mem.memoryTypeCount)
      return 1;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr,
                            req.size, j};
    CHECK(vkAllocateMemory(dev, &ai, nullptr, &allocations[i]));
    CHECK(vkBindBufferMemory(dev, buf, allocations[i], 0));
    CHECK(vkMapMemory(dev, allocations[i], 0, sizes[i], 0, &mapped[i]));
  }
  auto w = (unsigned char *)mapped[0];
  auto x = (_Float16 *)mapped[1];
  auto y = (float *)mapped[2];
  std::mt19937 rng(42);
  for (size_t i = 0; i < sizes[0]; i++)
    w[i] = rng();
  // Dyadic values with bounded integer sums. Q4 tests all six scale bits.
  for (size_t i = 0; i < sizes[0]; i += block) {
    w[i] = 0;
    w[i + 1] = bits == 4 ? 0x20 : 0x28;
    if (bits == 4) {
      w[i + 2] = 0;
      w[i + 3] = 0x24;
    }
  }
  for (int i = 0; i < m * k; i++)
    x[i] = static_cast<_Float16>(float(int(rng() % 7) - 3) / 8);
  memset(y, 0xff, sizes[2]);
  VkDescriptorSetLayoutCreateInfo lc{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lc.bindingCount = 3;
  lc.pBindings = bindings;
  VkDescriptorSetLayout layout;
  CHECK(vkCreateDescriptorSetLayout(dev, &lc, nullptr, &layout));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pc.poolSizeCount = pc.maxSets = 1;
  pc.pPoolSizes = &ps;
  VkDescriptorPool pool;
  CHECK(vkCreateDescriptorPool(dev, &pc, nullptr, &pool));
  VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                 nullptr, pool, 1, &layout};
  VkDescriptorSet set;
  CHECK(vkAllocateDescriptorSets(dev, &sa, &set));
  for (int i = 0; i < 3; i++) {
    VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr.dstSet = set;
    wr.dstBinding = i;
    wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr.descriptorCount = 1;
    wr.pBufferInfo = &buffers[i];
    vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
  }
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &layout;
  VkPipelineLayout pipelineLayout;
  CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &pipelineLayout));
  std::ifstream in(argv[3], std::ios::binary | std::ios::ate);
  auto bytes = in.tellg();
  if (bytes <= 0 || bytes > 1048576 || bytes % 4)
    return 1;
  std::vector<uint32_t> code(bytes / 4);
  in.seekg(0);
  if (!in.read((char *)code.data(), bytes))
    return 1;
  VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sc.codeSize = bytes;
  sc.pCode = code.data();
  VkShaderModule shader;
  CHECK(vkCreateShaderModule(dev, &sc, nullptr, &shader));
  VkComputePipelineCreateInfo ci{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.layout = pipelineLayout;
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
              nullptr,
              0,
              VK_SHADER_STAGE_COMPUTE_BIT,
              shader,
              "main",
              nullptr};
  VkPipeline pipeline;
  CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr,
                                 &pipeline));
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  VkCommandPool commands;
  CHECK(vkCreateCommandPool(dev, &cp, nullptr, &commands));
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                 nullptr, commands,
                                 VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(dev, &ca, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CHECK(vkBeginCommandBuffer(cmd, &begin));
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout,
                          0, 1, &set, 0, nullptr);
  vkCmdDispatch(cmd, m == 1 ? n / 4 : n / 64, m == 1 ? 1 : m / 64, 1);
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr,
                       0, nullptr);
  CHECK(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  std::array<double, 9> times;
  for (int i = -3; i < 9; i++) {
    auto start = std::chrono::steady_clock::now();
    CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
    if (i >= 0)
      times[i] = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count();
  }
  std::sort(times.begin(), times.end());
  double sec = times[4];
  printf("Q%d M%d %.6f ms %.4f %s ", bits, m, sec * 1000,
         m == 1 ? sizes[0] / sec / 1e9 : 2. * m * n * k / sec / 1e12,
         m == 1 ? "GB/s" : "TFLOP/s");
  for (int i = 0; i < m * n; i++)
    if (!std::isfinite(y[i]))
      return 2;
  int checks = m == 1 ? n : 4096;
  for (int i = 0; i < checks; i++) {
    int idx = m == 1 ? i : (i * 104729u) % (m * n);
    float ref = 0;
    for (int j = 0; j < k; j++) {
      auto b = w + ((idx % n) * k + j) / width * block;
      float v;
      if (bits == 4) {
        int g = j / 32 % 8;
        auto s = b + 4;
        int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) + 16 * (s[g - 4] >> 6);
        int min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + 16 * (s[g] >> 6);
        int q = (b[16 + j % 32 + 32 * (g / 2)] >> (4 * (g % 2))) & 15;
        v = (scale * q - 2 * min) / 128.f;
      } else
        v = (signed char)b[2 + j % 32] / 32.f;
      ref += v * float(x[(idx / n) * k + j]);
    }
    if (memcmp(&ref, y + idx, 4)) {
      printf("mismatch %d %g %g\n", idx, ref, y[idx]);
      return 2;
    }
  }
  printf("%d exact\n", checks);
  vkDestroyCommandPool(dev, commands, nullptr);
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyShaderModule(dev, shader, nullptr);
  vkDestroyPipelineLayout(dev, pipelineLayout, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyDescriptorSetLayout(dev, layout, nullptr);
  for (int i = 0; i < 3; i++) {
    vkUnmapMemory(dev, allocations[i]);
    vkDestroyBuffer(dev, buffers[i].buffer, nullptr);
    vkFreeMemory(dev, allocations[i], nullptr);
  }
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(inst, nullptr);
}
