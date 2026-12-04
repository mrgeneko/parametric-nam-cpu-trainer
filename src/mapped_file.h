// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <string>

namespace pnam {
// read-only memory map
class MappedFile {
public:
	explicit MappedFile(const std::string& path);
	~MappedFile();
	MappedFile(const MappedFile&) = delete;
	MappedFile& operator=(const MappedFile&) = delete;
	const char* data() const { return data_; }
	size_t size() const { return size_; }

private:
	const char* data_ = nullptr;
	size_t size_ = 0;
};
} // namespace pnam
