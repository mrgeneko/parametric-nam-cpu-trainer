# Writes pnam_version.h at every build, so the commit is never stale. The file only changes when the text does.
set(commit "")
find_program(GIT git)
if(GIT AND EXISTS ${SOURCE}/.git)
  execute_process(COMMAND ${GIT} -C ${SOURCE} describe --always --dirty --abbrev=7 --exclude=*
                  OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT commit AND DEFINED ENV{GITHUB_SHA}) # the MSYS2 shell on the Windows runner has no git
  string(SUBSTRING "$ENV{GITHUB_SHA}" 0 7 commit)
endif()
if(commit)
  set(VERSION "${VERSION} (${commit})")
endif()
file(CONFIGURE OUTPUT ${OUT} CONTENT "#define PNAM_VERSION \"@VERSION@\"\n" @ONLY)
