# CANN's legacy preprocess build passes these compiler outputs to ld.lld
# again on each invocation. Regenerate only files that it already relinked.
foreach(target aic_obj aiv_obj m200_obj)
  file(GLOB_RECURSE objects "${preprocess_dir}/CMakeFiles/${target}.dir/*.o")
  foreach(object IN LISTS objects)
    file(READ "${object}" magic LIMIT 4 HEX)
    file(READ "${object}" elf_type OFFSET 16 LIMIT 2 HEX)
    # Ascend device binaries are little-endian. Preserve relocatable objects.
    if(magic STREQUAL "7f454c46" AND elf_type STREQUAL "0200")
      file(REMOVE "${object}")
    endif()
  endforeach()
endforeach()
