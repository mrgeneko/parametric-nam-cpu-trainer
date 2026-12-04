// SPDX-License-Identifier: MIT
#include "mapped_file.h"

#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pnam {

#ifdef _WIN32
MappedFile::MappedFile(const std::string& path) {
	HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
	if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
	LARGE_INTEGER n;
	if (!GetFileSizeEx(f, &n) || n.QuadPart == 0) { CloseHandle(f); throw std::runtime_error("empty file " + path); }
	HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
	CloseHandle(f);
	if (!m) throw std::runtime_error("cannot map " + path);
	data_ = static_cast<const char*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
	CloseHandle(m);
	if (!data_) throw std::runtime_error("cannot map " + path);
	size_ = static_cast<size_t>(n.QuadPart);
}
MappedFile::~MappedFile() { if (data_) UnmapViewOfFile(data_); }
#else
MappedFile::MappedFile(const std::string& path) {
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) throw std::runtime_error("cannot open " + path);
	struct stat st {};
	if (fstat(fd, &st) != 0 || st.st_size == 0) { ::close(fd); throw std::runtime_error("empty file " + path); }
	void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
	::close(fd);
	if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
	data_ = static_cast<const char*>(p);
	size_ = static_cast<size_t>(st.st_size);
}
MappedFile::~MappedFile() { if (data_) munmap(const_cast<char*>(data_), size_); }
#endif

} // namespace pnam
