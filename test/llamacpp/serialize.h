#ifndef SERIALIZER_H
#define SERIALIZER_H

// Standard C headers (no third-party dependencies)
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// Configuration Constants (unified for client and server)
#define MAX_FUNC_NAME_LEN 255  // Max length of processing function name
#define FLOAT_BYTES       4    // 32-bit float = 4 Bytes (IEEE 754)
#define FP16_BYTES        2    // 16-bit float = 2 Bytes (IEEE 754)
#define BUF_SIZE          0x80000 // Default buffer size for socket recv/send

// Data structure for multi float arrays (for serialization/deserialization)
// Store function name + array count + array lengths + float array data
typedef struct {
    char func_name[MAX_FUNC_NAME_LEN + 1]; // +1 for ASCII '\0' terminator
    uint32_t arr_count;                    // Number of float arrays (≥1)
    uint32_t *arr_lens;                     // Dynamic array: length of each float array
    uint16_t **data_arrays;                   // 2D dynamic array: multi float arrays data
} NpuRpcData;

/**
 * @brief Serialize NpuRpcData to binary byte stream (network byte order)
 * @param msg: Pointer to the initialized NpuRpcData (valid data required)
 * @param out_buf: Output pointer to the serialized buffer (dynamically allocated, need free by caller)
 * @return Total length of serialized byte stream (≥0 for success, -1 for failure)
 * @note out_buf is allocated inside this function, must call free(out_buf) after use
 */
int serialize(const NpuRpcData *msg, uint8_t *out_buf);

/**
 * @brief Deserialize binary byte stream to NpuRpcData (host byte order)
 * @param bin_data: Input binary byte stream (from socket recv)
 * @param msg: Output pointer to NpuRpcData (need call free_float_array_msg(msg) after use)
 * @return 0 for success, -1 for failure
 */
int deserialize(const uint8_t *bin_data, NpuRpcData *msg);

/**
 * @brief Free dynamically allocated memory in NpuRpcData
 * @param msg: Pointer to NpuRpcData with dynamic memory
 * @note Must call this function after using deserialize() to avoid memory leaks
 */
void free_float_array_msg(NpuRpcData *msg);

#endif // SERIALIZER_H