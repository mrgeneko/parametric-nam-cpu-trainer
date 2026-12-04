// SPDX-License-Identifier: MIT
#include "audio_io.h"

#include <cstdint>
#include <cstring>
#include <regex>
#include <stdexcept>

#include "json.h"

namespace pnam {

namespace {
uint32_t u32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24); }
uint16_t u16(const unsigned char* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
void put32(std::string& s, uint32_t v) { for (int i = 0; i < 4; i++) s += static_cast<char>(v >> (8 * i)); }
void put16(std::string& s, uint16_t v) { for (int i = 0; i < 2; i++) s += static_cast<char>(v >> (8 * i)); }
} // namespace

std::vector<float> readWav(const std::string& path, int* sampleRate) {
	const std::string file = readFile(path);
	const auto* d = reinterpret_cast<const unsigned char*>(file.data());
	const size_t n = file.size();
	auto fail = [&](const std::string& why) -> std::runtime_error { return std::runtime_error(path + ": " + why); };
	if (n < 12 || std::memcmp(d, "RIFF", 4) || std::memcmp(d + 8, "WAVE", 4)) throw fail("not a RIFF/WAVE file");
	int format = 0, channels = 0, bits = 0, rate = 0;
	const unsigned char* data = nullptr;
	size_t dataSize = 0;
	for (size_t o = 12; o + 8 <= n;) {
		const size_t len = u32(d + o + 4);
		const size_t body = o + 8, avail = n - body;
		if (!std::memcmp(d + o, "fmt ", 4) && len >= 16 && avail >= len) {
			format = u16(d + body);
			channels = u16(d + body + 2);
			rate = static_cast<int>(u32(d + body + 4));
			bits = u16(d + body + 14);
			if (format == 0xfffe && len >= 40) format = u16(d + body + 24);
		} else if (!std::memcmp(d + o, "data", 4)) {
			data = d + body;
			dataSize = std::min(len, avail);
		}
		o = body + len + (len & 1);
	}
	if (!data || channels < 1) throw fail("no fmt/data chunk");
	const bool pcm = format == 1 && (bits == 16 || bits == 24 || bits == 32);
	const bool flt = format == 3 && (bits == 32 || bits == 64);
	if (!pcm && !flt) throw fail("unsupported WAV encoding (need PCM 16/24/32 or float 32/64)");
	const int bytes = bits / 8;
	const size_t frames = dataSize / (static_cast<size_t>(bytes) * channels);
	std::vector<float> out(frames);
	for (size_t f = 0; f < frames; f++) {
		double sum = 0;
		for (int c = 0; c < channels; c++) {
			const unsigned char* p = data + (f * channels + c) * bytes;
			double v;
			if (flt && bits == 32) { float x; std::memcpy(&x, p, 4); v = x; }
			else if (flt) { std::memcpy(&v, p, 8); }
			else if (bits == 16) v = static_cast<int16_t>(u16(p)) / 32768.0;
			else if (bits == 24) {
				int32_t x = p[0] | (p[1] << 8) | (p[2] << 16);
				if (x & 0x800000) x -= 0x1000000;
				v = x / 8388608.0;
			} else v = static_cast<int32_t>(u32(p)) / 2147483648.0;
			sum += v;
		}
		out[f] = static_cast<float>(sum / channels);
	}
	if (sampleRate) *sampleRate = rate;
	return out;
}

void writeWavFloat(const std::string& path, const std::vector<float>& x, int sampleRate) {
	std::string s = "RIFF";
	const uint32_t bytes = static_cast<uint32_t>(x.size() * 4);
	put32(s, 36 + bytes);
	s += "WAVEfmt ";
	put32(s, 16);
	put16(s, 3);
	put16(s, 1);
	put32(s, sampleRate);
	put32(s, sampleRate * 4);
	put16(s, 4);
	put16(s, 32);
	s += "data";
	put32(s, bytes);
	s.append(reinterpret_cast<const char*>(x.data()), bytes);
	writeFileAtomic(path, s);
}

NpyHeader parseNpy(const char* data, size_t size, const std::string& what) {
	auto fail = [&](const std::string& why) -> std::runtime_error { return std::runtime_error(what + ": " + why); };
	const auto* d = reinterpret_cast<const unsigned char*>(data);
	if (size < 12 || std::memcmp(d, "\x93NUMPY", 6)) throw fail("not an NPY file");
	size_t headerLen, start;
	if (d[6] == 1) { headerLen = u16(d + 8); start = 10; }
	else { headerLen = u32(d + 8); start = 12; }
	if (start + headerLen > size) throw fail("truncated header");
	const std::string h(data + start, headerLen);
	if (h.find("'<f4'") == std::string::npos) throw fail("dtype must be float32 ('<f4')");
	if (h.find("'fortran_order': False") == std::string::npos) throw fail("must be C order");
	std::smatch m;
	if (!std::regex_search(h, m, std::regex(R"('shape':\s*\(\s*(\d+)\s*,\s*(\d+)\s*,?\s*\))")))
		throw fail("must be 2-D [combos, samples]");
	NpyHeader r;
	r.rows = std::stoull(m[1]);
	r.cols = std::stoull(m[2]);
	r.offset = start + headerLen;
	if (r.cols == 0 || r.rows > (size - r.offset) / 4 / r.cols) throw fail("truncated data");
	return r;
}

void writeNpy(const std::string& path, const std::vector<float>& x, size_t rows, size_t cols) {
	std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
	                std::to_string(cols) + "), }";
	while ((10 + h.size() + 1) % 64) h += ' ';
	h += '\n';
	std::string s("\x93NUMPY\x01\x00", 8);
	put16(s, static_cast<uint16_t>(h.size()));
	s += h;
	s.append(reinterpret_cast<const char*>(x.data()), x.size() * 4);
	writeFileAtomic(path, s);
}

} // namespace pnam
