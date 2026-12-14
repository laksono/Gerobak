#include <stdio.h>

size_t read_cache_size(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;

    size_t value;
    char suffix;

    if (fscanf(f, "%zu%c", &value, &suffix) != 2) {
        fclose(f);
        return 0;
    }

    fclose(f);

    switch (suffix) {
    case 'K':
        return value * 1024;
    case 'M':
        return value * 1024 * 1024;
    default:
        return value;
    }
}

size_t get_l1d_size(void)
{
    return read_cache_size(
        "/sys/devices/system/cpu/cpu0/cache/index0/size");
}

size_t get_l2_size(void)
{
    return read_cache_size(
        "/sys/devices/system/cpu/cpu0/cache/index2/size");
}


