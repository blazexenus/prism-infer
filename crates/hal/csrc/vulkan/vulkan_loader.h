#ifndef PRISM_VULKAN_LOADER_H
#define PRISM_VULKAN_LOADER_H

/*
 * Zero-SDK-dependency minimal C11 Vulkan 1.2 loader & ABI declarations.
 * Dynamically loads `libvulkan.so.1` (Linux) or `vulkan-1.dll` (Windows) at runtime.
 * Explicitly rejects macOS / MoltenVK per `prism-infer` L1/L2 backend rules.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define PRISM_VKAPI_PTR __stdcall
#else
#include <dlfcn.h>
#define PRISM_VKAPI_PTR
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VK_NULL_HANDLE 0
#define VK_TRUE 1u
#define VK_FALSE 0u
#define VK_WHOLE_SIZE (~0ULL)

#define VK_SUCCESS 0
#define VK_TIMEOUT 2
#define VK_ERROR_DEVICE_LOST (-4)
#define VK_ERROR_INCOMPATIBLE_DRIVER (-9)

#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
    ((((uint32_t)(variant)) << 29) | (((uint32_t)(major)) << 22) | (((uint32_t)(minor)) << 12) | ((uint32_t)(patch)))
#define VK_API_VERSION_1_1 VK_MAKE_API_VERSION(0, 1, 1, 0)
#define VK_API_VERSION_1_2 VK_MAKE_API_VERSION(0, 1, 2, 0)

#define VK_UUID_SIZE 16u
#define VK_LUID_SIZE 8u
#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256u
#define VK_MAX_EXTENSION_NAME_SIZE 256u
#define VK_MAX_MEMORY_TYPES 32u
#define VK_MAX_MEMORY_HEAPS 16u

typedef uint32_t VkBool32;
typedef uint32_t VkFlags;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;

typedef struct VkInstance_T* VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T* VkDevice;
typedef struct VkQueue_T* VkQueue;
typedef struct VkCommandBuffer_T* VkCommandBuffer;

typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkPipeline;
typedef uint64_t VkCommandPool;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;

typedef enum VkStructureType {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES = 1000071004,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
    VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES = 1000280000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000
} VkStructureType;

typedef enum VkPhysicalDeviceType {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4
} VkPhysicalDeviceType;

typedef enum VkSharingMode {
    VK_SHARING_MODE_EXCLUSIVE = 0
} VkSharingMode;

typedef enum VkDescriptorType {
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
} VkDescriptorType;

typedef enum VkCommandBufferLevel {
    VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
} VkCommandBufferLevel;

typedef enum VkPipelineBindPoint {
    VK_PIPELINE_BIND_POINT_COMPUTE = 1
} VkPipelineBindPoint;

#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020u
#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT 0x00000001u
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT 0x00020000u
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001u
#define VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT 0x00000002u
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002u
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u
#define VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT 0x00000001u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800u
#define VK_ACCESS_SHADER_READ_BIT 0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT 0x00000040u

typedef struct VkApplicationInfo {
    VkStructureType sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkExtensionProperties {
    char extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkPhysicalDeviceLimits {
    uint32_t maxImageDimension1D;
    uint32_t maxImageDimension2D;
    uint32_t maxImageDimension3D;
    uint32_t maxImageDimensionCube;
    uint32_t maxImageArrayLayers;
    uint32_t maxTexelBufferElements;
    uint32_t maxUniformBufferRange;
    uint32_t maxStorageBufferRange;
    uint32_t maxPushConstantsSize;
    uint32_t maxMemoryAllocationCount;
    uint32_t maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity;
    VkDeviceSize sparseAddressSpaceSize;
    uint32_t maxBoundDescriptorSets;
    uint32_t maxPerStageDescriptorSamplers;
    uint32_t maxPerStageDescriptorUniformBuffers;
    uint32_t maxPerStageDescriptorStorageBuffers;
    uint32_t maxPerStageDescriptorSampledImages;
    uint32_t maxPerStageDescriptorStorageImages;
    uint32_t maxPerStageDescriptorInputAttachments;
    uint32_t maxPerStageResources;
    uint32_t maxDescriptorSetSamplers;
    uint32_t maxDescriptorSetUniformBuffers;
    uint32_t maxDescriptorSetUniformBuffersDynamic;
    uint32_t maxDescriptorSetStorageBuffers;
    uint32_t maxDescriptorSetStorageBuffersDynamic;
    uint32_t maxDescriptorSetSampledImages;
    uint32_t maxDescriptorSetStorageImages;
    uint32_t maxDescriptorSetInputAttachments;
    uint32_t maxVertexInputAttributes;
    uint32_t maxVertexInputBindings;
    uint32_t maxVertexInputAttributeOffset;
    uint32_t maxVertexInputBindingStride;
    uint32_t maxVertexOutputComponents;
    uint32_t maxTessellationGenerationLevel;
    uint32_t maxTessellationPatchSize;
    uint32_t maxTessellationControlPerVertexInputComponents;
    uint32_t maxTessellationControlPerVertexOutputComponents;
    uint32_t maxTessellationControlPerPatchOutputComponents;
    uint32_t maxTessellationControlTotalOutputComponents;
    uint32_t maxTessellationEvaluationInputComponents;
    uint32_t maxTessellationEvaluationOutputComponents;
    uint32_t maxGeometryShaderInvocations;
    uint32_t maxGeometryInputComponents;
    uint32_t maxGeometryOutputComponents;
    uint32_t maxGeometryOutputVertices;
    uint32_t maxGeometryTotalOutputComponents;
    uint32_t maxFragmentInputComponents;
    uint32_t maxFragmentOutputAttachments;
    uint32_t maxFragmentDualSrcAttachments;
    uint32_t maxFragmentCombinedOutputResources;
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits;
    uint32_t subTexelPrecisionBits;
    uint32_t mipmapPrecisionBits;
    uint32_t maxDrawIndexedIndexValue;
    uint32_t maxDrawIndirectCount;
    float maxSamplerLodBias;
    float maxSamplerAnisotropy;
    uint32_t maxViewports;
    uint32_t maxViewportDimensions[2];
    float viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment;
    VkDeviceSize minUniformBufferOffsetAlignment;
    VkDeviceSize minStorageBufferOffsetAlignment;
    int32_t minTexelOffset;
    uint32_t maxTexelOffset;
    int32_t minTexelGatherOffset;
    uint32_t maxTexelGatherOffset;
    float minInterpolationOffset;
    float maxInterpolationOffset;
    uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth;
    uint32_t maxFramebufferHeight;
    uint32_t maxFramebufferLayers;
    VkFlags framebufferColorSampleCounts;
    VkFlags framebufferDepthSampleCounts;
    VkFlags framebufferStencilSampleCounts;
    VkFlags framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    VkFlags sampledImageColorSampleCounts;
    VkFlags sampledImageIntegerSampleCounts;
    VkFlags sampledImageDepthSampleCounts;
    VkFlags sampledImageStencilSampleCounts;
    VkFlags storageImageSampleCounts;
    uint32_t maxSampleMaskWords;
    VkBool32 timestampComputeAndGraphics;
    float timestampPeriod;
    uint32_t maxClipDistances;
    uint32_t maxCullDistances;
    uint32_t maxCombinedClipAndCullDistances;
    uint32_t discreteQueuePriorities;
    float pointSizeRange[2];
    float lineWidthRange[2];
    float pointSizeGranularity;
    float lineWidthGranularity;
    VkBool32 strictLines;
    VkBool32 standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment;
    VkDeviceSize optimalBufferCopyRowPitchAlignment;
    VkDeviceSize nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    VkPhysicalDeviceType deviceType;
    char deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t pipelineCacheUUID[VK_UUID_SIZE];
    VkPhysicalDeviceLimits limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct VkPhysicalDeviceIDProperties {
    VkStructureType sType;
    void* pNext;
    uint8_t deviceUUID[VK_UUID_SIZE];
    uint8_t driverUUID[VK_UUID_SIZE];
    uint8_t deviceLUID[VK_LUID_SIZE];
    uint32_t deviceNodeMask;
    VkBool32 deviceLUIDValid;
} VkPhysicalDeviceIDProperties;

typedef struct VkPhysicalDeviceSubgroupProperties {
    VkStructureType sType;
    void* pNext;
    uint32_t subgroupSize;
    VkFlags supportedStages;
    VkFlags supportedOperations;
    VkBool32 quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct VkPhysicalDeviceFeatures {
    VkBool32 words[55];
} VkPhysicalDeviceFeatures;

typedef struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceFeatures features;
} VkPhysicalDeviceFeatures2;

typedef struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    VkStructureType sType;
    void* pNext;
    VkBool32 bufferDeviceAddress;
    VkBool32 bufferDeviceAddressCaptureReplay;
    VkBool32 bufferDeviceAddressMultiDevice;
} VkPhysicalDeviceBufferDeviceAddressFeatures;

typedef struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 cooperativeMatrix;
    VkBool32 cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

typedef struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    VkStructureType sType;
    void* pNext;
    VkBool32 shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    VkSharingMode sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkMemoryAllocateFlagsInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t deviceMask;
} VkMemoryAllocateFlagsInfo;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkBufferDeviceAddressInfo {
    VkStructureType sType;
    const void* pNext;
    VkBuffer buffer;
} VkBufferDeviceAddressInfo;

typedef struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
} VkShaderModuleCreateInfo;

typedef struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    VkDescriptorType descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkPipelineLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct VkComputePipelineCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct VkWriteDescriptorSet {
    VkStructureType sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    VkDescriptorType descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkCommandPool commandPool;
    VkCommandBufferLevel level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkMemoryBarrier {
    VkStructureType sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct VkFenceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
} VkFenceCreateInfo;

typedef struct VkSubmitInfo {
    VkStructureType sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const VkSemaphore* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const VkSemaphore* pSignalSemaphores;
} VkSubmitInfo;

typedef void (PRISM_VKAPI_PTR* PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (PRISM_VKAPI_PTR* PFN_vkGetInstanceProcAddr)(VkInstance, const char*);
typedef PFN_vkVoidFunction (PRISM_VKAPI_PTR* PFN_vkGetDeviceProcAddr)(VkDevice, const char*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyInstance)(VkInstance, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyDevice)(VkDevice, const void*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void*);
typedef void (PRISM_VKAPI_PTR* PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
typedef void (PRISM_VKAPI_PTR* PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
typedef void (PRISM_VKAPI_PTR* PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkDeviceAddress (PRISM_VKAPI_PTR* PFN_vkGetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
typedef void (PRISM_VKAPI_PTR* PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef void (PRISM_VKAPI_PTR* PFN_vkCmdBindPipeline)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
typedef void (PRISM_VKAPI_PTR* PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
typedef void (PRISM_VKAPI_PTR* PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
typedef void (PRISM_VKAPI_PTR* PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void (PRISM_VKAPI_PTR* PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
typedef void (PRISM_VKAPI_PTR* PFN_vkDestroyFence)(VkDevice, VkFence, const void*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkResetFences)(VkDevice, uint32_t, const VkFence*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkDeviceWaitIdle)(VkDevice);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkQueueWaitIdle)(VkQueue);
typedef void (PRISM_VKAPI_PTR* PFN_vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkFreeDescriptorSets)(VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet*);
typedef int32_t (PRISM_VKAPI_PTR* PFN_vkResetDescriptorPool)(VkDevice, VkDescriptorPool, VkFlags);
typedef void (PRISM_VKAPI_PTR* PFN_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);

typedef struct PrismVkLoader {
#ifdef _WIN32
    HMODULE lib_handle;
#else
    void* lib_handle;
#endif
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr;
    PFN_vkCreateInstance create_instance;
    PFN_vkDestroyInstance destroy_instance;
    PFN_vkEnumeratePhysicalDevices enumerate_physical_devices;
    PFN_vkEnumerateDeviceExtensionProperties enumerate_device_extensions;
    PFN_vkGetPhysicalDeviceProperties get_physical_device_properties;
    PFN_vkGetPhysicalDeviceProperties2 get_physical_device_properties2;
    PFN_vkGetPhysicalDeviceFeatures2 get_physical_device_features2;
    PFN_vkGetPhysicalDeviceMemoryProperties get_physical_device_memory_properties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_physical_device_queue_family_properties;
    PFN_vkCreateDevice create_device;
    PFN_vkDestroyDevice destroy_device;
    PFN_vkGetDeviceQueue get_device_queue;
    PFN_vkCreateBuffer create_buffer;
    PFN_vkDestroyBuffer destroy_buffer;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements;
    PFN_vkAllocateMemory allocate_memory;
    PFN_vkFreeMemory free_memory;
    PFN_vkBindBufferMemory bind_buffer_memory;
    PFN_vkMapMemory map_memory;
    PFN_vkUnmapMemory unmap_memory;
    PFN_vkGetBufferDeviceAddress get_buffer_device_address;
    PFN_vkCreateShaderModule create_shader_module;
    PFN_vkDestroyShaderModule destroy_shader_module;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout;
    PFN_vkCreatePipelineLayout create_pipeline_layout;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout;
    PFN_vkCreateComputePipelines create_compute_pipelines;
    PFN_vkDestroyPipeline destroy_pipeline;
    PFN_vkCreateDescriptorPool create_descriptor_pool;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets;
    PFN_vkUpdateDescriptorSets update_descriptor_sets;
    PFN_vkCreateCommandPool create_command_pool;
    PFN_vkDestroyCommandPool destroy_command_pool;
    PFN_vkAllocateCommandBuffers allocate_command_buffers;
    PFN_vkBeginCommandBuffer begin_command_buffer;
    PFN_vkEndCommandBuffer end_command_buffer;
    PFN_vkResetCommandBuffer reset_command_buffer;
    PFN_vkCmdBindPipeline cmd_bind_pipeline;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets;
    PFN_vkCmdPushConstants cmd_push_constants;
    PFN_vkCmdDispatch cmd_dispatch;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier;
    PFN_vkCreateFence create_fence;
    PFN_vkDestroyFence destroy_fence;
    PFN_vkResetFences reset_fences;
    PFN_vkWaitForFences wait_for_fences;
    PFN_vkQueueSubmit queue_submit;
    PFN_vkDeviceWaitIdle device_wait_idle;
    PFN_vkQueueWaitIdle queue_wait_idle;
    PFN_vkFreeCommandBuffers free_command_buffers;
    PFN_vkFreeDescriptorSets free_descriptor_sets;
    PFN_vkResetDescriptorPool reset_descriptor_pool;
    PFN_vkCmdFillBuffer cmd_fill_buffer;
} PrismVkLoader;

static inline int prism_vk_is_macos_blocked_platform(void) {
#ifdef __APPLE__
    return 1;
#else
    return 0;
#endif
}

static inline void prism_vk_unload_driver(PrismVkLoader* vk) {
    if (!vk) return;
#ifdef _WIN32
    if (vk->lib_handle) FreeLibrary(vk->lib_handle);
#else
    if (vk->lib_handle) dlclose(vk->lib_handle);
#endif
    for (size_t i = 0; i < sizeof(*vk); ++i) {
        ((volatile uint8_t*)vk)[i] = 0;
    }
}

static inline int prism_vk_load_driver(PrismVkLoader* vk) {
    if (!vk) return -1;
    for (size_t i = 0; i < sizeof(*vk); ++i) {
        ((volatile uint8_t*)vk)[i] = 0;
    }
    /* macOS strictly prohibits MoltenVK: Metal handles Apple Silicon UMA directly. */
#ifdef __APPLE__
    return -2;
#elif defined(_WIN32)
    vk->lib_handle = LoadLibraryA("vulkan-1.dll");
    if (!vk->lib_handle) return -2;
    vk->get_instance_proc_addr =
        (PFN_vkGetInstanceProcAddr)GetProcAddress(vk->lib_handle, "vkGetInstanceProcAddr");
#else
    vk->lib_handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk->lib_handle) {
        vk->lib_handle = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!vk->lib_handle) return -2;
    vk->get_instance_proc_addr =
        (PFN_vkGetInstanceProcAddr)dlsym(vk->lib_handle, "vkGetInstanceProcAddr");
#endif
    if (!vk->get_instance_proc_addr) {
        prism_vk_unload_driver(vk);
        return -2;
    }
    vk->create_instance = (PFN_vkCreateInstance)vk->get_instance_proc_addr(NULL, "vkCreateInstance");
    if (!vk->create_instance) {
        prism_vk_unload_driver(vk);
        return -2;
    }
    return 0;
}

typedef struct PrismVulkanProbeCaps {
    uint32_t supports_bda_64bit;
    uint32_t supports_cooperative_matrix;
    uint32_t supports_integer_dot_product;
    uint32_t tdr_chunk_tokens;
    uint32_t blocked_moltenvk_on_macos;
    uint32_t driver_available;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t is_discrete_gpu;
    uint32_t max_workgroup_size_x;
    uint64_t total_memory_bytes;
    uint8_t device_uuid[16];
    char arch_tag[32];
    char device_name[128];
} PrismVulkanProbeCaps;

static inline int prism_vk_resolve_instance_procs(PrismVkLoader* api, VkInstance inst) {
    PFN_vkGetInstanceProcAddr gipa = api->get_instance_proc_addr;
    api->destroy_instance = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
    api->enumerate_physical_devices = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    api->enumerate_device_extensions = (PFN_vkEnumerateDeviceExtensionProperties)gipa(inst, "vkEnumerateDeviceExtensionProperties");
    api->get_physical_device_properties = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
    api->get_physical_device_properties2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(inst, "vkGetPhysicalDeviceProperties2");
    api->get_physical_device_features2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(inst, "vkGetPhysicalDeviceFeatures2");
    api->get_physical_device_memory_properties = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    api->get_physical_device_queue_family_properties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    api->create_device = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
    api->get_device_proc_addr = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
    return (api->destroy_instance && api->enumerate_physical_devices &&
            api->get_physical_device_properties && api->get_physical_device_memory_properties &&
            api->get_physical_device_queue_family_properties && api->create_device &&
            api->get_device_proc_addr) ? 0 : -1;
}

static inline int prism_vk_resolve_device_procs(PrismVkLoader* api, VkDevice dev) {
    PFN_vkGetDeviceProcAddr gdpa = api->get_device_proc_addr;
#define PRISM_LOAD_VK_DEV(field, sym) api->field = (PFN_##sym)gdpa(dev, #sym)
    PRISM_LOAD_VK_DEV(destroy_device, vkDestroyDevice);
    PRISM_LOAD_VK_DEV(get_device_queue, vkGetDeviceQueue);
    PRISM_LOAD_VK_DEV(create_buffer, vkCreateBuffer);
    PRISM_LOAD_VK_DEV(destroy_buffer, vkDestroyBuffer);
    PRISM_LOAD_VK_DEV(get_buffer_memory_requirements, vkGetBufferMemoryRequirements);
    PRISM_LOAD_VK_DEV(allocate_memory, vkAllocateMemory);
    PRISM_LOAD_VK_DEV(free_memory, vkFreeMemory);
    PRISM_LOAD_VK_DEV(bind_buffer_memory, vkBindBufferMemory);
    PRISM_LOAD_VK_DEV(map_memory, vkMapMemory);
    PRISM_LOAD_VK_DEV(unmap_memory, vkUnmapMemory);
    PRISM_LOAD_VK_DEV(get_buffer_device_address, vkGetBufferDeviceAddress);
    if (!api->get_buffer_device_address) {
        api->get_buffer_device_address =
            (PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddressKHR");
    }
    PRISM_LOAD_VK_DEV(create_shader_module, vkCreateShaderModule);
    PRISM_LOAD_VK_DEV(destroy_shader_module, vkDestroyShaderModule);
    PRISM_LOAD_VK_DEV(create_descriptor_set_layout, vkCreateDescriptorSetLayout);
    PRISM_LOAD_VK_DEV(destroy_descriptor_set_layout, vkDestroyDescriptorSetLayout);
    PRISM_LOAD_VK_DEV(create_pipeline_layout, vkCreatePipelineLayout);
    PRISM_LOAD_VK_DEV(destroy_pipeline_layout, vkDestroyPipelineLayout);
    PRISM_LOAD_VK_DEV(create_compute_pipelines, vkCreateComputePipelines);
    PRISM_LOAD_VK_DEV(destroy_pipeline, vkDestroyPipeline);
    PRISM_LOAD_VK_DEV(create_descriptor_pool, vkCreateDescriptorPool);
    PRISM_LOAD_VK_DEV(destroy_descriptor_pool, vkDestroyDescriptorPool);
    PRISM_LOAD_VK_DEV(allocate_descriptor_sets, vkAllocateDescriptorSets);
    PRISM_LOAD_VK_DEV(update_descriptor_sets, vkUpdateDescriptorSets);
    PRISM_LOAD_VK_DEV(create_command_pool, vkCreateCommandPool);
    PRISM_LOAD_VK_DEV(destroy_command_pool, vkDestroyCommandPool);
    PRISM_LOAD_VK_DEV(allocate_command_buffers, vkAllocateCommandBuffers);
    PRISM_LOAD_VK_DEV(begin_command_buffer, vkBeginCommandBuffer);
    PRISM_LOAD_VK_DEV(end_command_buffer, vkEndCommandBuffer);
    PRISM_LOAD_VK_DEV(reset_command_buffer, vkResetCommandBuffer);
    PRISM_LOAD_VK_DEV(cmd_bind_pipeline, vkCmdBindPipeline);
    PRISM_LOAD_VK_DEV(cmd_bind_descriptor_sets, vkCmdBindDescriptorSets);
    PRISM_LOAD_VK_DEV(cmd_push_constants, vkCmdPushConstants);
    PRISM_LOAD_VK_DEV(cmd_dispatch, vkCmdDispatch);
    PRISM_LOAD_VK_DEV(cmd_pipeline_barrier, vkCmdPipelineBarrier);
    PRISM_LOAD_VK_DEV(create_fence, vkCreateFence);
    PRISM_LOAD_VK_DEV(destroy_fence, vkDestroyFence);
    PRISM_LOAD_VK_DEV(reset_fences, vkResetFences);
    PRISM_LOAD_VK_DEV(wait_for_fences, vkWaitForFences);
    PRISM_LOAD_VK_DEV(queue_submit, vkQueueSubmit);
    PRISM_LOAD_VK_DEV(device_wait_idle, vkDeviceWaitIdle);
    PRISM_LOAD_VK_DEV(queue_wait_idle, vkQueueWaitIdle);
    PRISM_LOAD_VK_DEV(free_command_buffers, vkFreeCommandBuffers);
    PRISM_LOAD_VK_DEV(free_descriptor_sets, vkFreeDescriptorSets);
    PRISM_LOAD_VK_DEV(reset_descriptor_pool, vkResetDescriptorPool);
    PRISM_LOAD_VK_DEV(cmd_fill_buffer, vkCmdFillBuffer);
#undef PRISM_LOAD_VK_DEV
    return (api->destroy_device && api->get_device_queue && api->create_buffer &&
            api->allocate_memory && api->bind_buffer_memory && api->map_memory &&
            api->create_shader_module && api->create_compute_pipelines &&
            api->create_command_pool && api->allocate_command_buffers &&
            api->create_fence && api->queue_submit) ? 0 : -1;
}

static inline int prism_vk_has_ext(const VkExtensionProperties* exts, uint32_t count, const char* name) {
    for (uint32_t i = 0u; i < count; ++i) {
        const char* a = exts[i].extensionName;
        const char* b = name;
        while (*a && *a == *b) { ++a; ++b; }
        if (*a == *b) return 1;
    }
    return 0;
}

static inline void prism_vk_derive_fallback_uuid(
    uint32_t vendor_id, uint32_t device_id, const char* name, uint64_t total_mem, uint8_t out[16]
) {
    uint64_t h0 = 0xCBF29CE484222325ull ^ ((uint64_t)vendor_id << 32) ^ (uint64_t)device_id;
    uint64_t h1 = 0xAF63BD4C8601B7DFull ^ total_mem;
    for (const char* p = name; p && *p; ++p) {
        h0 = (h0 ^ (uint64_t)(uint8_t)*p) * 0x00000100000001B3ull;
        h1 = ((h1 ^ (uint64_t)(uint8_t)*p) * 0x9E3779B185EBCA87ull) ^ (h1 >> 17);
    }
    for (int i = 0; i < 8; ++i) {
        out[i] = (uint8_t)((h0 >> ((7 - i) * 8)) & 0xFFu);
        out[8 + i] = (uint8_t)((h1 >> ((7 - i) * 8)) & 0xFFu);
    }
    out[6] = (uint8_t)((out[6] & 0x0Fu) | 0x50u);
    out[8] = (uint8_t)((out[8] & 0x3Fu) | 0x80u);
}

static inline void prism_vk_zero_bytes(void* ptr, size_t n) {
    volatile uint8_t* p = (volatile uint8_t*)ptr;
    for (size_t i = 0u; i < n; ++i) p[i] = 0u;
}

static inline int prism_vk_select_physical_device(
    const PrismVkLoader* api,
    VkInstance inst,
    VkPhysicalDevice* out_pd,
    uint32_t* out_qf,
    VkPhysicalDeviceProperties* out_props,
    VkPhysicalDeviceMemoryProperties* out_mem
) {
    uint32_t dev_cnt = 0u;
    VkPhysicalDevice devs[32];
    if (api->enumerate_physical_devices(inst, &dev_cnt, NULL) != VK_SUCCESS || dev_cnt == 0u) return -1;
    if (dev_cnt > 32u) dev_cnt = 32u;
    if (api->enumerate_physical_devices(inst, &dev_cnt, devs) != VK_SUCCESS || dev_cnt == 0u) return -1;
    int best_score = -1;
    *out_pd = NULL;
    for (uint32_t di = 0u; di < dev_cnt; ++di) {
        VkPhysicalDeviceProperties p;
        VkPhysicalDeviceMemoryProperties mp;
        prism_vk_zero_bytes(&p, sizeof(p));
        prism_vk_zero_bytes(&mp, sizeof(mp));
        api->get_physical_device_properties(devs[di], &p);
        api->get_physical_device_memory_properties(devs[di], &mp);
        uint32_t qf_cnt = 0u;
        api->get_physical_device_queue_family_properties(devs[di], &qf_cnt, NULL);
        if (qf_cnt == 0u) continue;
        if (qf_cnt > 32u) qf_cnt = 32u;
        VkQueueFamilyProperties qfs[32];
        api->get_physical_device_queue_family_properties(devs[di], &qf_cnt, qfs);
        uint32_t found_qf = UINT32_MAX;
        for (uint32_t qi = 0u; qi < qf_cnt; ++qi) {
            if ((qfs[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) { found_qf = qi; break; }
        }
        if (found_qf == UINT32_MAX) continue;
        int score = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1000 :
                    (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 500 :
                    (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) ? 200 : 50;
        if (score > best_score) {
            best_score = score;
            *out_pd = devs[di];
            *out_qf = found_qf;
            *out_props = p;
            *out_mem = mp;
        }
    }
    return (*out_pd != NULL) ? 0 : -1;
}

static inline void prism_vk_probe_device_features(
    const PrismVkLoader* api,
    VkPhysicalDevice pd,
    const VkPhysicalDeviceProperties* props,
    uint64_t dev_local_bytes,
    PrismVulkanProbeCaps* caps,
    int* out_has_bda_ext
) {
    uint32_t ext_cnt = 0u;
    VkExtensionProperties* exts = NULL;
    if (api->enumerate_device_extensions &&
        api->enumerate_device_extensions(pd, NULL, &ext_cnt, NULL) == VK_SUCCESS && ext_cnt > 0u) {
        exts = (VkExtensionProperties*)calloc(ext_cnt, sizeof(VkExtensionProperties));
        if (exts && api->enumerate_device_extensions(pd, NULL, &ext_cnt, exts) != VK_SUCCESS) {
            ext_cnt = 0u;
        }
    }
    int has_bda_ext = exts ? prism_vk_has_ext(exts, ext_cnt, "VK_KHR_buffer_device_address") : 0;
    int has_coop_ext = exts ? prism_vk_has_ext(exts, ext_cnt, "VK_KHR_cooperative_matrix") : 0;
    int has_idp_ext = exts ? prism_vk_has_ext(exts, ext_cnt, "VK_KHR_shader_integer_dot_product") : 0;
    free(exts);
    if (out_has_bda_ext) *out_has_bda_ext = has_bda_ext;

    if (api->get_physical_device_properties2) {
        VkPhysicalDeviceIDProperties idp;
        prism_vk_zero_bytes(&idp, sizeof(idp));
        idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp, *props };
        api->get_physical_device_properties2(pd, &p2);
        for (int i = 0; i < 16; ++i) caps->device_uuid[i] = idp.deviceUUID[i];
    }
    int uuid_zero = 1;
    for (int i = 0; i < 16; ++i) { if (caps->device_uuid[i] != 0u) { uuid_zero = 0; break; } }
    if (uuid_zero) {
        prism_vk_derive_fallback_uuid(
            props->vendorID, props->deviceID, props->deviceName, dev_local_bytes, caps->device_uuid);
    }

    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, NULL, VK_FALSE, VK_FALSE, VK_FALSE
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, NULL, VK_FALSE, VK_FALSE
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures idp_f = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, NULL, VK_FALSE
    };
    if (api->get_physical_device_features2) {
        void* chain = NULL;
        if (has_idp_ext || props->apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0)) {
            idp_f.pNext = chain; chain = &idp_f;
        }
        if (has_coop_ext) { coop.pNext = chain; chain = &coop; }
        if (has_bda_ext || props->apiVersion >= VK_API_VERSION_1_2) { bda.pNext = chain; chain = &bda; }
        VkPhysicalDeviceFeatures2 f2;
        prism_vk_zero_bytes(&f2, sizeof(f2));
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = chain;
        api->get_physical_device_features2(pd, &f2);
    }
    caps->supports_bda_64bit = bda.bufferDeviceAddress ? 1u : 0u;
    caps->supports_cooperative_matrix = (has_coop_ext && coop.cooperativeMatrix) ? 1u : 0u;
    caps->supports_integer_dot_product = idp_f.shaderIntegerDotProduct ? 1u : 0u;
}

#ifdef __cplusplus
}
#endif

#endif /* PRISM_VULKAN_LOADER_H */
