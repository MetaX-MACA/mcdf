/*
 * Copyright (c) 2025 MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 */

#ifndef FAKE_KVIKIO
#define FAKE_KVIKIO
#include <cassert>
#include<string>
#include<future>
// #include<thread>
//  not support kvikio on mgpu
namespace kvikio{
  class FileHandle{
    public:
    FileHandle() noexcept =default;
    ~FileHandle() noexcept =default;
    FileHandle(const FileHandle&)  =default;
    FileHandle(FileHandle&& o) noexcept = default;
    FileHandle& operator=( FileHandle const&)  =default;
    FileHandle& operator=( FileHandle&& o)  =default;
    FileHandle(const std::string& file_path,
              const std::string& flags="r"){}
    [[nodiscard]] bool closed() const noexcept{return true;}
    std::future<std::size_t> pwrite(const void* buf,
                                  std::size_t size,
                                  std::size_t file_offset = 0,
                                  std::size_t task_size   = 0){
      assert(0);
      std::packaged_task<std::size_t()> task([]{return 0;});
      std::future<std::size_t>  f = task.get_future();
      return f;
    }
    std::future<std::size_t> pread(void* buf,
                                 std::size_t size,
                                 std::size_t file_offset = 0,
                                 std::size_t task_size   = 0){
      assert(0);
      std::packaged_task<std::size_t()> task([]{return 0;});
      std::future<std::size_t>  f = task.get_future();
      return f;

    }
  };
}// namespace kvikio
#endif
