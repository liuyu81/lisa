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
#define BUF_SIZE          0x20000 // Default buffer size for socket recv/send

// Data structure for multi float arrays (for serialization/deserialization)
// Store function name + array count + array lengths + float array data
typedef struct {
    char func_name[MAX_FUNC_NAME_LEN + 1]; // +1 for ASCII '\0' terminator
    uint32_t arr_count;                    // Number of float arrays (≥1)
    uint32_t *arr_lens;                     // Dynamic array: length of each float array
    float **float_arrays;                   // 2D dynamic array: multi float arrays data
} FloatArrayMsg;

/**
 * @brief Serialize FloatArrayMsg to binary byte stream (network byte order)
 * @param msg: Pointer to the initialized FloatArrayMsg (valid data required)
 * @param out_buf: Output pointer to the serialized buffer (dynamically allocated, need free by caller)
 * @return Total length of serialized byte stream (≥0 for success, -1 for failure)
 * @note out_buf is allocated inside this function, must call free(out_buf) after use
 */
int serialize(const FloatArrayMsg *msg, uint8_t **out_buf);

/**
 * @brief Deserialize binary byte stream to FloatArrayMsg (host byte order)
 * @param bin_data: Input binary byte stream (from socket recv)
 * @param msg: Output pointer to FloatArrayMsg (need call free_float_array_msg(msg) after use)
 * @return 0 for success, -1 for failure
 */
int deserialize(const uint8_t *bin_data, FloatArrayMsg *msg);

/**
 * @brief Free dynamically allocated memory in FloatArrayMsg
 * @param msg: Pointer to FloatArrayMsg with dynamic memory
 * @note Must call this function after using deserialize() to avoid memory leaks
 */
void free_float_array_msg(FloatArrayMsg *msg);

#endif // SERIALIZER_H