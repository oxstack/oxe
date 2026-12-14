#include "check.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <vulkan/vulkan.h>
using namespace std;
#define VK(x)                                                                                      \
  do {                                                                                             \
    VkResult r = (x);                                                                              \
    if (r) {                                                                                       \
      fprintf(stderr, "line %d Vulkan error %d\n", __LINE__, r);                                   \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)
int main() {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ic.pApplicationInfo = &app;
  VkInstance instance;
  VK(vkCreateInstance(&ic, nullptr, &instance));
  uint32_t count = 1;
  VkPhysicalDevice pd;
  VK(vkEnumeratePhysicalDevices(instance, &count, &pd));
  VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
  VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  driver.pNext = &sg;
  vkGetPhysicalDeviceProperties2(pd, &props);
  auto &p = props.properties;
  fprintf(stderr, "%s %s %s Vulkan %d.%d.%d\n", p.deviceName, driver.driverName, driver.driverInfo,
          VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
          VK_API_VERSION_PATCH(p.apiVersion));
  fprintf(stderr, "subgroup %u\n", sg.subgroupSize);
  if (sg.subgroupSize != 32 || !(sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT))
    return 1;
  if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
    return 1;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, nullptr);
  vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, families.data());
  uint32_t f = 0;
  while (f < count && !(families[f].queueFlags & VK_QUEUE_COMPUTE_BIT))
    f++;
  if (f == count)
    return 1;
  float priority = 1;
  VkDeviceQueueCreateInfo qc{
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, f, 1, &priority};
  VkPhysicalDeviceShaderFloat16Int8Features half{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, nullptr, VK_TRUE};
  VkPhysicalDevice16BitStorageFeatures storage{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &half, VK_TRUE};
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &storage, 0, 1, &qc};
  VkDevice dev;
  VK(vkCreateDevice(pd, &dc, nullptr, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, f, 0, &queue);
  VkCommandPool pool;
  VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                             VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, f};
  VK(vkCreateCommandPool(dev, &pc, nullptr, &pool));
  VkCommandBuffer cmd;
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                 VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VK(vkAllocateCommandBuffers(dev, &ca, &cmd));
  VkDescriptorSetLayoutBinding bindings[3];
  for (unsigned i = 0; i < 3; i++)
    bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
  VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                     0, 3, bindings};
  VkDescriptorSetLayout layout;
  VK(vkCreateDescriptorSetLayout(dev, &lc, nullptr, &layout));
  VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo dpc{
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
  VkDescriptorPool dp;
  VK(vkCreateDescriptorPool(dev, &dpc, nullptr, &dp));
  VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1,
                                 &layout};
  VkDescriptorSet set;
  VK(vkAllocateDescriptorSets(dev, &sa, &set));
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
  VkPipelineLayoutCreateInfo plc{
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &layout, 1, &range};
  VkPipelineLayout pl;
  VK(vkCreatePipelineLayout(dev, &plc, nullptr, &pl));
  constexpr size_t bytes = 512ul << 20;
  if (p.limits.maxStorageBufferRange < bytes)
    return 1;
  VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 2 * bytes + bytes / 4,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
  VkBuffer buf;
  VK(vkCreateBuffer(dev, &bc, nullptr, &buf));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev, buf, &req);
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  unsigned t = 0;
  for (; t < mp.memoryTypeCount; t++)
    if ((req.memoryTypeBits & (1u << t)) && (mp.memoryTypes[t].propertyFlags & 6) == 6)
      break;
  if (t == mp.memoryTypeCount)
    return 1;
  VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, t};
  VkDeviceMemory mem;
  VK(vkAllocateMemory(dev, &ma, nullptr, &mem));
  VK(vkBindBufferMemory(dev, buf, mem, 0));
  void *ptr;
  VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr));
  for (unsigned i = 0; i < 3; i++) {
    VkDescriptorBufferInfo bi{buf, i == 2 ? bytes + bytes / 4 : i * bytes,
                              i == 1 ? bytes / 4 : bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, i, 0, 1,
                               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &bi};
    vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
  }
  for (string op : {"fp16", "fp32", "dit16", "dit32", "attn", "sub", "sub256", "ada", "norm",
                    "qkrope", "rope3", "conv"}) {
    ifstream file(op + ".spv", ios::binary | ios::ate);
    if (!file)
      return 2;
    vector<uint32_t> code(file.tellg() / 4);
    file.seekg(0);
    file.read((char *)code.data(), code.size() * 4);
    VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                code.size() * 4, code.data()};
    VkShaderModule shader;
    VK(vkCreateShaderModule(dev, &sc, nullptr, &shader));
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                nullptr,
                0,
                VK_SHADER_STAGE_COMPUTE_BIT,
                shader,
                "main"};
    cp.layout = pl;
    VkPipeline pipe;
    VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe));
    bool h = op == "fp16" || op == "dit16", conv = op == "conv",
         attn = op == "attn" || op == "sub" || op == "sub256", ada = op == "ada",
         rope = op == "qkrope" || op == "norm" || op == "rope3";
    float *a = (float *)ptr, *b = a + bytes / 4, *c = b + bytes / 16;
    for (int m : {128, 1024, 4096}) {
      if (m == 128 && (conv || attn || ada || rope))
        continue;
      int k = conv                    ? 128
              : op == "sub256"        ? 256
              : attn || rope          ? 128
              : op.starts_with("dit") ? 4608
                                      : 3072,
          n = k;
      int side = m == 1024 ? 512 : 1024;
      int rows = conv ? side * side : rope ? m * 24 : m;
      int nb = conv ? 9 * k * k : attn ? 2 * m * k : rope ? 64 * k : ada ? 3 * k : k * n;
      auto fill = [&](float *dest, int len) {
        for (int i = 0; i < len; i++) {
          float v = ((i * 13 + i / 17) % 15 - 7) / 64.f;
          if (h)
            ((_Float16 *)dest)[i] = (_Float16)v;
          else
            dest[i] = v;
        }
      };
      fill(a, rows * k);
      fill(b, nb);
      if (rope)
        for (int i = 0; i < nb; i += 2) {
          float theta = (i / k) * powf(10000.f, -(i % 64) / 64.f);
          b[i] = cosf(theta);
          b[i + 1] = sinf(theta);
        }
      int shape[] = {conv ? side : m, k, n};
      VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      VK(vkBeginCommandBuffer(cmd, &begin));
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
      vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, shape);
      if (ada || rope)
        vkCmdDispatch(cmd, rows / 128, 128, 1);
      else if (attn)
        vkCmdDispatch(cmd, op.starts_with("sub") ? m : m / 32, 1, 1);
      else
        vkCmdDispatch(cmd, n / 32, rows / 32, 1);
      VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_HOST_READ_BIT};
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                           1, &barrier, 0, nullptr, 0, nullptr);
      VK(vkEndCommandBuffer(cmd));
      VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      sub.commandBufferCount = 1;
      sub.pCommandBuffers = &cmd;
      for (int run = -1; run < 3; run++) {
        auto start = chrono::steady_clock::now();
        VK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
        double ops = attn          ? 4. * m * m * k
                     : ada || rope ? 8. * rows * k
                                   : 2. * rows * k * n * (conv ? 9 : 1);
        if (run >= 0)
          printf("gpu,%s,%d,%d,%.5f,%.3f\n", op.c_str(), conv ? side : m, run, ms, ops / ms / 1e6);
        fflush(stdout);
      }
      check(op, m, k, rows, a, b, c);
    }
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, shader, nullptr);
  }
  vkUnmapMemory(dev, mem);
  vkDestroyBuffer(dev, buf, nullptr);
  vkFreeMemory(dev, mem, nullptr);
  vkDestroyDescriptorPool(dev, dp, nullptr);
  vkDestroyPipelineLayout(dev, pl, nullptr);
  vkDestroyDescriptorSetLayout(dev, layout, nullptr);
  vkDestroyCommandPool(dev, pool, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(instance, nullptr);
}
