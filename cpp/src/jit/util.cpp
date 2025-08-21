/*
 * 2025 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 */

/*
 * Copyright (c) 2019-2023, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <string>

namespace cudf {
namespace jit {
struct get_data_ptr_functor {
  /**
   * @brief Gets the data pointer from a column_view
   */
  template <typename T, CUDF_ENABLE_IF(is_rep_layout_compatible<T>())>
  void const* operator()(column_view const& view)
  {
    return static_cast<const void*>(view.template data<T>());
  }

  template <typename T, CUDF_ENABLE_IF(not is_rep_layout_compatible<T>())>
  void const* operator()(column_view const& view)
  {
    CUDF_FAIL("Invalid data type for JIT operation");
  }

  /**
   * @brief Gets the data pointer from a scalar
   */
  template <typename T, CUDF_ENABLE_IF(is_rep_layout_compatible<T>())>
  void const* operator()(scalar const& s)
  {
    using ScalarType = scalar_type_t<T>;
    auto s1          = static_cast<ScalarType const*>(&s);
    return static_cast<const void*>(s1->data());
  }

  template <typename T, CUDF_ENABLE_IF(not is_rep_layout_compatible<T>())>
  void const* operator()(scalar const& s)
  {
    CUDF_FAIL("Invalid data type for JIT operation");
  }
};

const void* get_data_ptr(column_view const& view)
{
  return type_dispatcher<dispatch_storage_type>(view.type(), get_data_ptr_functor{}, view);
}

const void* get_data_ptr(scalar const& s)
{
  return type_dispatcher<dispatch_storage_type>(s.type(), get_data_ptr_functor{}, s);
}

// std::string get_type_name(data_type type)
// {
//   // TODO: Remove in JIT type utils PR
//   // issue-18845 mcrtc need type real name. not alias such as int32_t.timestamp is still failed. this is not final fix. need rtc more change.
//   switch (type.id()) {
//     case type_id::LIST: return CUDF_STRINGIFY(List);
//     case type_id::STRUCT: return CUDF_STRINGIFY(Struct);
//     case type_id::DECIMAL32: return CUDF_STRINGIFY(int);
//     case type_id::DECIMAL64: return CUDF_STRINGIFY(long);
//     case type_id::DECIMAL128: return CUDF_STRINGIFY(__int128_t);
//     case type_id::INT8: return CUDF_STRINGIFY(signed char);
//     case type_id::INT16: return CUDF_STRINGIFY(short);
//     case type_id::INT32: return CUDF_STRINGIFY(int);
//     case type_id::INT64: return CUDF_STRINGIFY(long);
//     case type_id::UINT8: return CUDF_STRINGIFY(unsigned char);
//     case type_id::UINT16: return CUDF_STRINGIFY(unsigned short);
//     case type_id::UINT32: return CUDF_STRINGIFY(unsigned int);
//     case type_id::UINT64: return CUDF_STRINGIFY(unsigned long);

//     default: break;
//   }

//   return type_dispatcher(type, type_to_name{});
// }

}  // namespace jit
}  // namespace cudf
