
#ifndef HOST_REFERENCE_H
#define HOST_REFERENCE_H
#define barrier() __asm__ __volatile__("": : :"memory")
//placeholders
void host_wait(int){}
void host_exit(int){}
void set_sim_finish_flag(int err) {}

int mem_read(const int* p) { 
  int a=*p;
  barrier();
  return a;
}

long long mem_read_ll(const long long* p) { 
  long long a=*p;
  barrier(); 
  return a;
}

void mem_write(int* p, const int d) { 
  *p = d; 
  barrier();
}
void mem_write_ll(long long* p, const long long d) { 
  *p = d; 
  barrier();
}

int cfg_dmi_read(long long* p) {
  int d = mem_read((int*)p);
  return d;
}

void cfg_dmi_write(long long* p, int d) {
  const int data = (const int)d;
  mem_write((int*)p, data);
}

int cfg_arcsync_read(int* p) {
  int d = mem_read(p);
  return d;
}

void cfg_arcsync_write(int* p, int d) {
  const int data = (const int)d;
  mem_write(p, data);
}

long long cfg_dmi_long_read(long long* p) {
  long long d = mem_read_ll((long long*)p);
  return d;
}

void cfg_dmi_long_write(long long* p, long long d) {
  const long long data = d;
  mem_write_ll((long long*)p, data);
}

#endif