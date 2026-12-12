#include "../zero/mgpu/tp_sum8.h"

#include <CL/cl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char* message) {
  if (!ok) {
    std::printf("FAIL: %s\n", message);
    std::exit(1);
  }
}

void cl_check(cl_int status, const char* message) {
  if (status != CL_SUCCESS) {
    std::printf("FAIL: %s (%d)\n", message, status);
    std::exit(1);
  }
}

std::string platform_name(cl_platform_id platform) {
  size_t size = 0;
  cl_check(clGetPlatformInfo(platform, CL_PLATFORM_NAME, 0, nullptr, &size), "platform name size");
  std::string name(size, '\0');
  cl_check(clGetPlatformInfo(platform, CL_PLATFORM_NAME, size, name.data(), nullptr), "platform name");
  if (!name.empty() && name.back() == '\0') name.pop_back();
  return name;
}

std::string read_source(const char* path) {
  std::ifstream file(path, std::ios::binary);
  check(file.good(), "open kernel source");
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

void run_case(cl_context context, cl_command_queue queue, cl_kernel pack, cl_kernel unpack,
              const std::vector<float>& input) {
  const size_t count = input.size();
  const size_t block_count = (count + kTpSum8BlockSize - 1) / kTpSum8BlockSize;
  std::vector<int8_t> expected_values;
  std::vector<float> expected_scales;
  check(tp_sum8_quantize(input.data(), count, expected_values, expected_scales), "CPU reference quantizes");

  cl_int status = CL_SUCCESS;
  cl_mem src = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              count * sizeof(float), const_cast<float*>(input.data()), &status);
  cl_check(status, "create source buffer");
  cl_mem values = clCreateBuffer(context, CL_MEM_READ_WRITE, count * sizeof(int8_t), nullptr, &status);
  cl_check(status, "create values buffer");
  cl_mem scales = clCreateBuffer(context, CL_MEM_READ_WRITE, block_count * sizeof(float), nullptr, &status);
  cl_check(status, "create scales buffer");
  cl_mem dst = clCreateBuffer(context, CL_MEM_READ_WRITE, count * sizeof(float), nullptr, &status);
  cl_check(status, "create destination buffer");

  const cl_ulong n = static_cast<cl_ulong>(count);
  cl_check(clSetKernelArg(pack, 0, sizeof(src), &src), "set pack source");
  cl_check(clSetKernelArg(pack, 1, sizeof(values), &values), "set pack values");
  cl_check(clSetKernelArg(pack, 2, sizeof(scales), &scales), "set pack scales");
  cl_check(clSetKernelArg(pack, 3, sizeof(n), &n), "set pack length");
  const size_t blocks = block_count;
  cl_check(clEnqueueNDRangeKernel(queue, pack, 1, nullptr, &blocks, nullptr, 0, nullptr, nullptr),
           "enqueue pack");

  std::vector<int8_t> actual_values(count);
  std::vector<float> actual_scales(block_count);
  cl_check(clEnqueueReadBuffer(queue, values, CL_TRUE, 0, count * sizeof(int8_t), actual_values.data(),
                               0, nullptr, nullptr), "read packed values");
  cl_check(clEnqueueReadBuffer(queue, scales, CL_TRUE, 0, block_count * sizeof(float), actual_scales.data(),
                               0, nullptr, nullptr), "read block scales");
  check(actual_values == expected_values, "OpenCL packed bytes match CPU helper");
  check(actual_scales == expected_scales, "OpenCL block scales match CPU helper");

  std::vector<float> initial(count);
  for (size_t i = 0; i < count; ++i) initial[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 8.0f;
  cl_check(clEnqueueWriteBuffer(queue, dst, CL_TRUE, 0, count * sizeof(float), initial.data(),
                                0, nullptr, nullptr), "write initial destination");
  cl_check(clSetKernelArg(unpack, 0, sizeof(dst), &dst), "set unpack destination");
  cl_check(clSetKernelArg(unpack, 1, sizeof(values), &values), "set unpack values");
  cl_check(clSetKernelArg(unpack, 2, sizeof(scales), &scales), "set unpack scales");
  const cl_ulong value_off = 0, scale_off = 0;
  cl_check(clSetKernelArg(unpack, 3, sizeof(value_off), &value_off), "set unpack value offset");
  cl_check(clSetKernelArg(unpack, 4, sizeof(scale_off), &scale_off), "set unpack scale offset");
  cl_check(clSetKernelArg(unpack, 5, sizeof(n), &n), "set unpack length");
  cl_check(clEnqueueNDRangeKernel(queue, unpack, 1, nullptr, &count, nullptr, 0, nullptr, nullptr),
           "enqueue unpack-add");
  std::vector<float> actual_output(count);
  cl_check(clEnqueueReadBuffer(queue, dst, CL_TRUE, 0, count * sizeof(float), actual_output.data(),
                               0, nullptr, nullptr), "read unpack output");
  std::vector<float> decoded(count);
  tp_sum8_dequantize(expected_values, expected_scales, count, decoded.data());
  for (size_t i = 0; i < count; ++i)
    check(actual_output[i] == initial[i] + decoded[i], "unpack-add matches CPU decode and add");

  clReleaseMemObject(dst);
  clReleaseMemObject(scales);
  clReleaseMemObject(values);
  clReleaseMemObject(src);
}
}  // namespace

int main(int argc, char** argv) {
  check(argc == 2, "usage: test_tp_sum8_opencl <kernel-source>");
  cl_uint platform_count = 0;
  cl_check(clGetPlatformIDs(0, nullptr, &platform_count), "query OpenCL platforms");
  check(platform_count == 1, "only the isolated pocl platform is visible");
  cl_platform_id platform = nullptr;
  cl_check(clGetPlatformIDs(1, &platform, nullptr), "get OpenCL platform");
  check(platform_name(platform) == "Portable Computing Language", "platform is pocl");

  cl_uint all_device_count = 0;
  cl_check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &all_device_count), "query devices");
  check(all_device_count > 0, "pocl exposes a device");
  std::vector<cl_device_id> all_devices(all_device_count);
  cl_check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, all_device_count, all_devices.data(), nullptr),
           "get all devices");
  for (cl_device_id device : all_devices) {
    cl_device_type type = 0;
    cl_check(clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(type), &type, nullptr), "get device type");
    check((type & CL_DEVICE_TYPE_CPU) != 0 && (type & CL_DEVICE_TYPE_GPU) == 0,
          "every visible device is CPU only");
  }

  cl_device_id device = all_devices.front();
  cl_int status = CL_SUCCESS;
  cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
  cl_check(status, "create pocl context");
  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &status);
  cl_check(status, "create pocl queue");

  const std::string source = read_source(argv[1]);
  const char* source_ptr = source.c_str();
  const size_t source_size = source.size();
  cl_program program = clCreateProgramWithSource(context, 1, &source_ptr, &source_size, &status);
  cl_check(status, "create OpenCL program");
  status = clBuildProgram(program, 1, &device, "", nullptr, nullptr);
  if (status != CL_SUCCESS) {
    size_t size = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
    std::string log(size, '\0');
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
    std::printf("FAIL: build kernels (%d):\n%s\n", status, log.c_str());
    return 1;
  }
  cl_kernel pack = clCreateKernel(program, "tp_sum8_pack", &status);
  cl_check(status, "create pack kernel");
  cl_kernel unpack = clCreateKernel(program, "tp_sum8_unpack_add", &status);
  cl_check(status, "create unpack kernel");

  std::vector<float> zeros(513, 0.0f);
  run_case(context, queue, pack, unpack, zeros);

  std::vector<float> outlier(513);
  for (size_t i = 0; i < outlier.size(); ++i)
    outlier[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 9.0f;
  outlier[3] = 1000000.0f;
  outlier[4] = -1000000.0f;
  run_case(context, queue, pack, unpack, outlier);

  std::vector<float> equal(256, -3.5f);
  run_case(context, queue, pack, unpack, equal);

  std::vector<float> endpoints(256, 1.0f);
  endpoints[0] = std::numeric_limits<float>::max();
  endpoints[1] = -std::numeric_limits<float>::max();
  run_case(context, queue, pack, unpack, endpoints);

  std::vector<float> random(1027);
  uint32_t state = 0x12345678u;
  for (float& value : random) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(static_cast<int32_t>(state)) / 2147483648.0f;
  }
  run_case(context, queue, pack, unpack, random);

  clReleaseKernel(unpack);
  clReleaseKernel(pack);
  clReleaseProgram(program);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);
  std::puts("test_tp_sum8_opencl: all passed on isolated pocl CPU");
  return 0;
}
