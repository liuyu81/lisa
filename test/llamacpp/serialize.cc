#include "serialize.h"

static int is_little_endian(void) {
    union {
        uint32_t u32;  // 4-byte unsigned integer
        uint8_t  u8;   // 1-byte unsigned integer (points to the union's first address)
    } test = {.u32 = 0x01020304};  // Big-endian expected: 01 02 03 04; Little-endian actual storage: 04 03 02 01
    // In little-endian, union's first address (u8) points to low byte 04; in big-endian, points to high byte 01
    return (test.u8 == 0x04) ? 1 : 0;
}

uint32_t my_htonl(uint32_t host_int32) {
    if (!is_little_endian()) {
        // Host is big-endian, consistent with network byte order, return directly
        return host_int32;
    }
    // Host is little-endian, need to convert to big-endian: swap byte order
    return ((host_int32 & 0x000000FF) << 24) |  // Original low byte (0-7 bits) shift to high byte (24-31 bits)
           ((host_int32 & 0x0000FF00) << 8)  |  // Original second low byte (8-15 bits) shift to second high byte (16-23 bits)
           ((host_int32 & 0x00FF0000) >> 8)  |  // Original second high byte (16-23 bits) shift to second low byte (8-15 bits)
           ((host_int32 & 0xFF000000) >> 24);   // Original high byte (24-31 bits) shift to low byte (0-7 bits)
}

uint32_t my_ntohl(uint32_t net_int32) {
    // Logic is exactly the same as my_htonl: network order is big-endian, conversion to host order only needs byte reversal if host is little-endian
    return my_htonl(net_int32);
}

// Serialization core function
int serialize(const FloatArrayMsg *msg, uint8_t **out_buf) {
    // Step 1: Validate input parameters
    if (msg == NULL || out_buf == NULL || msg->arr_count == 0 || 
        msg->arr_lens == NULL || msg->float_arrays == NULL || 
        strlen(msg->func_name) == 0 || strlen(msg->func_name) > MAX_FUNC_NAME_LEN) {
        printf("serialize: Invalid input parameters\n");
        return -1;
    }

    // Step 2: Calculate total serialized length
    uint8_t func_len = (uint8_t)strlen(msg->func_name);
    size_t total_len = 1 + func_len + 4; // 1B(func_len) + N(func_name) +4B(arr_count)
    
    // Add length for each array: 4B(len) + n×4B(float data)
    for (uint32_t i = 0; i < msg->arr_count; i++) {
        if (msg->arr_lens[i] == 0 || msg->float_arrays[i] == NULL) {
            printf("serialize: Array %ld is empty (invalid length)\n", i);
            return -1;
        }
        total_len += 4 + (msg->arr_lens[i] * FLOAT_BYTES);
    }

    // Step 3: Allocate dynamic buffer for serialized data
    *out_buf = (uint8_t *)malloc(total_len);
    if (*out_buf == NULL) {
        printf("serialize: Malloc failed for output buffer\n");
        return -1;
    }

    // Step 4: Assemble all fields (use pointer offset for splicing)
    uint8_t *p = *out_buf;

    // Field 1: Function name length (1B, uint8_t no need byte order conversion)
    *p++ = func_len;

    // Field 2: Function name ASCII bytes
    memcpy(p, msg->func_name, func_len);
    p += func_len;

    // Field3: Total array count (4B, host → network byte order)
    uint32_t arr_count_be = my_htonl(msg->arr_count);
    memcpy(p, &arr_count_be, 4);
    p += 4;

    // Field4: Each float array (length + data) in order
    for (uint32_t i = 0; i < msg->arr_count; i++) {
        // Subfield 1: Single array length (4B, host → network)
        uint32_t arr_len_be = my_htonl(msg->arr_lens[i]);
        memcpy(p, &arr_len_be, 4);
        p += 4;

        // Subfield 2: Float array data (each float → network byte order)
        for (uint32_t j = 0; j < msg->arr_lens[i]; j++) {
            // Convert float to uint32_t for byte order conversion (IEEE 754 memory layout)
            uint32_t float_val = my_htonl(*(uint32_t *)&(msg->float_arrays[i][j]));
            memcpy(p, &float_val, FLOAT_BYTES);
            p += FLOAT_BYTES;
        }
    }

    return (int)total_len; // Return total serialized length
}

// Deserialization core function
int deserialize(const uint8_t *bin_data, FloatArrayMsg *msg) {
    // Step1: Validate input parameters
    if (bin_data == NULL || msg == NULL) {
        printf("deserialize: Invalid input parameters\n");
        return -1;
    }

    // Initialize msg to zero (avoid garbage value)
    memset(msg, 0, sizeof(FloatArrayMsg));
    uint32_t ptr = 0; // Byte offset pointer for parsing

    // Step2: Parse Field1: Function name length (1B)
    uint8_t func_len = bin_data[ptr++];
    if (func_len == 0) {
        printf("deserialize: Invalid function name length: %u\n", func_len);
        return -1;
    }

    memcpy(msg->func_name, bin_data + ptr, func_len);
    msg->func_name[func_len] = '\0'; // Critical: ASCII string terminator
    ptr += func_len;

    uint32_t arr_count_be;
    memcpy(&arr_count_be, bin_data + ptr, 4);
    msg->arr_count = my_ntohl(arr_count_be);
    ptr += 4;
    if (msg->arr_count == 0) {
        printf("deserialize: Array count is zero (invalid)\n");
        return -1;
    }

    // Step5: Allocate dynamic memory for multi arrays
    // Allocate array for storing each array's length
    msg->arr_lens = (uint32_t *)malloc(msg->arr_count * sizeof(uint32_t));
    // Allocate 2D array for float data (first level)
    msg->float_arrays = (float **)malloc(msg->arr_count * sizeof(float *));
    if (msg->arr_lens == NULL || msg->float_arrays == NULL) {
        printf("deserialize: Malloc failed for array len/data %ld,%ld\n", msg->arr_count, msg->arr_count);
        free_float_array_msg(msg); // Free already allocated memory
        return -1;
    }

    // Step6: Parse each float array (length + data)
    for (uint32_t i = 0; i < msg->arr_count; i++) {
        uint32_t arr_len_be;
        memcpy(&arr_len_be, bin_data + ptr, 4);
        msg->arr_lens[i] = my_ntohl(arr_len_be);
        ptr += 4;
        if (msg->arr_lens[i] == 0) {
            printf("deserialize: Array %ld length is zero\n", i);
            free_float_array_msg(msg);
            return -1;
        }

        // Allocate memory for current float array data
        msg->float_arrays[i] = (float *)malloc(msg->arr_lens[i] * sizeof(float));
        if (msg->float_arrays[i] == NULL) {
            printf("deserialize: Malloc failed for array %ld data %ld\n", i, msg->arr_lens[i]);
            free_float_array_msg(msg);
            return -1;
        }

        // Parse float array data (each float: network → host)
        for (uint32_t j = 0; j < msg->arr_lens[i]; j++) {
            uint32_t float_val_be;
            memcpy(&float_val_be, bin_data + ptr, FLOAT_BYTES);
            // Convert back to float (network → host then cast)
            *(uint32_t *)&(msg->float_arrays[i][j]) = my_ntohl(float_val_be);
            ptr += FLOAT_BYTES;
        }
    }

    return 0; // Deserialize success
}

// Memory free function for FloatArrayMsg
void free_float_array_msg(FloatArrayMsg *msg) {
    if (msg == NULL) return;

    // Free each float array's data first (2D array inner layer)
    if (msg->float_arrays != NULL) {
        for (uint32_t i = 0; i < msg->arr_count; i++) {
            free(msg->float_arrays[i]);
            msg->float_arrays[i] = NULL;
        }
        free(msg->float_arrays);
        msg->float_arrays = NULL;
    }

    // Free array length buffer
    if (msg->arr_lens != NULL) {
        free(msg->arr_lens);
        msg->arr_lens = NULL;
    }

    // Reset basic fields
    msg->func_name[0] = '\0';
    msg->arr_count = 0;
}