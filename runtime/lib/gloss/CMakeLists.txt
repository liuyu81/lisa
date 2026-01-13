target_sources(
  lisa_runtime PRIVATE

  write.cc
  fstat.cc
  lseek.cc
  read.cc
  isatty.cc
  close.cc
  sbrk.cc
  getpid.cc
  kill.cc
)
