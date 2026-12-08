// SPDX-License-Identifier: MIT
#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace pnam {

const Json* Json::find(const std::string& key) const {
	for (const auto& m : members)
		if (m.first == key) return &m.second;
	return nullptr;
}
const Json& Json::at(const std::string& key) const {
	if (const Json* j = find(key)) return *j;
	throw std::runtime_error("JSON: missing key \"" + key + "\"");
}
Json& Json::set(const std::string& key, Json v) {
	type = Object;
	for (auto& m : members)
		if (m.first == key) {
			m.second = std::move(v);
			return *this;
		}
	members.emplace_back(key, std::move(v));
	return *this;
}
double Json::asNumber() const {
	if (type == Number) return number;
	if (type == Bool) return boolean ? 1 : 0;
	if (type == String) {
		char* end = nullptr;
		const double v = std::strtod(str.c_str(), &end);
		if (end != str.c_str() && *end == 0) return v;
	}
	throw std::runtime_error("JSON: expected a number");
}
const std::string& Json::asString() const {
	if (type != String) throw std::runtime_error("JSON: expected a string");
	return str;
}

namespace {

void dumpString(const std::string& s, std::string& o) {
	o += '"';
	for (unsigned char c : s) {
		if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); }
		else if (c == '\n') o += "\\n";
		else if (c == '\t') o += "\\t";
		else if (c == '\r') o += "\\r";
		else if (c < 0x20) {
			char b[8];
			std::snprintf(b, sizeof b, "\\u%04x", c);
			o += b;
		} else o += static_cast<char>(c);
	}
	o += '"';
}

void dumpValue(const Json& j, std::string& o) {
	switch (j.type) {
	case Json::Null: o += "null"; break;
	case Json::Bool: o += j.boolean ? "true" : "false"; break;
	case Json::Number: {
		char b[40];
		if (std::isnan(j.number)) o += "NaN";
		else if (std::isinf(j.number)) o += j.number > 0 ? "Infinity" : "-Infinity";
		else if (j.integer) {
			std::snprintf(b, sizeof b, "%lld", static_cast<long long>(j.number));
			o += b;
		} else {
			// shortest form that reads back to the same double
			for (int p = 9; p <= 17; p++) {
				std::snprintf(b, sizeof b, "%.*g", p, j.number);
				if (std::strtod(b, nullptr) == j.number) break;
			}
			o += b;
			if (std::string(b).find_first_of(".eE") == std::string::npos) o += ".0";
		}
		break;
	}
	case Json::String: dumpString(j.str, o); break;
	case Json::Array:
		o += '[';
		for (size_t i = 0; i < j.items.size(); i++) {
			if (i) o += ',';
			dumpValue(j.items[i], o);
		}
		o += ']';
		break;
	case Json::Object:
		o += '{';
		for (size_t i = 0; i < j.members.size(); i++) {
			if (i) o += ',';
			dumpString(j.members[i].first, o);
			o += ':';
			dumpValue(j.members[i].second, o);
		}
		o += '}';
		break;
	}
}

struct Parser {
	const char* p = nullptr;
	const char* end = nullptr;
	int depth = 0;
	[[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("JSON parse error: ") + what); }
	void ws() {
		while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
	}
	bool eat(const char* lit) {
		const std::string l = lit;
		if (static_cast<size_t>(end - p) >= l.size() && std::string(p, l.size()) == l) {
			p += l.size();
			return true;
		}
		return false;
	}
	unsigned hex4() {
		if (end - p < 4) fail("bad \\u escape");
		const unsigned v = static_cast<unsigned>(std::strtoul(std::string(p, 4).c_str(), nullptr, 16));
		p += 4;
		return v;
	}
	std::string string() {
		if (p >= end || *p != '"') fail("expected string");
		p++;
		std::string o;
		while (p < end && *p != '"') {
			if (*p != '\\') {
				o += *p++;
				continue;
			}
			if (++p >= end) fail("bad escape");
			const char c = *p++;
			if (c == 'n') o += '\n';
			else if (c == 't') o += '\t';
			else if (c == 'r') o += '\r';
			else if (c == 'b') o += '\b';
			else if (c == 'f') o += '\f';
			else if (c == 'u') {
				unsigned u = hex4();
				if (u >= 0xd800 && u < 0xdc00 && eat("\\u")) u = 0x10000 + ((u - 0xd800) << 10) + (hex4() - 0xdc00);
				if (u < 0x80) o += static_cast<char>(u);
				else if (u < 0x800) {
					o += static_cast<char>(0xc0 | (u >> 6));
					o += static_cast<char>(0x80 | (u & 63));
				} else if (u < 0x10000) {
					o += static_cast<char>(0xe0 | (u >> 12));
					o += static_cast<char>(0x80 | ((u >> 6) & 63));
					o += static_cast<char>(0x80 | (u & 63));
				} else {
					o += static_cast<char>(0xf0 | (u >> 18));
					o += static_cast<char>(0x80 | ((u >> 12) & 63));
					o += static_cast<char>(0x80 | ((u >> 6) & 63));
					o += static_cast<char>(0x80 | (u & 63));
				}
			} else o += c;
		}
		if (p >= end) fail("unterminated string");
		p++;
		return o;
	}
	Json value() {
		if (++depth > 100) fail("too deeply nested");
		ws();
		if (p >= end) fail("unexpected end");
		Json j;
		if (*p == '{') {
			p++;
			j = Json::object();
			ws();
			if (p < end && *p == '}') p++;
			else
				while (true) {
					ws();
					std::string k = string();
					ws();
					if (!eat(":")) fail("expected ':'");
					j.members.emplace_back(std::move(k), value());
					ws();
					if (eat("}")) break;
					if (!eat(",")) fail("expected ','");
				}
		} else if (*p == '[') {
			p++;
			j = Json::array();
			ws();
			if (p < end && *p == ']') p++;
			else
				while (true) {
					j.items.push_back(value());
					ws();
					if (eat("]")) break;
					if (!eat(",")) fail("expected ','");
				}
		} else if (*p == '"') j = Json(string());
		else if (eat("true")) j = Json(true);
		else if (eat("false")) j = Json(false);
		else if (eat("null")) j = Json();
		else if (eat("NaN")) j = Json(std::nan(""));
		else if (eat("Infinity")) j = Json(HUGE_VAL);
		else if (eat("-Infinity")) j = Json(-HUGE_VAL);
		else {
			const char* s = p;
			while (p < end && std::string("+-0123456789.eE").find(*p) != std::string::npos) p++;
			if (p == s) fail("unexpected character");
			const std::string num(s, p);
			j = Json(std::strtod(num.c_str(), nullptr));
			j.integer = num.find_first_of(".eE") == std::string::npos;
		}
		depth--;
		return j;
	}
};

} // namespace

std::string Json::dump() const {
	std::string o;
	dumpValue(*this, o);
	return o;
}

Json Json::parse(const std::string& text) {
	Parser ps{text.data(), text.data() + text.size()};
	Json j = ps.value();
	ps.ws();
	if (ps.p != ps.end) ps.fail("trailing data");
	return j;
}

std::string readFile(const std::string& path) {
	std::ifstream f(std::filesystem::path(path), std::ios::binary);
	if (!f) throw std::runtime_error("cannot open " + path);
	std::ostringstream s;
	s << f.rdbuf();
	return s.str();
}

void writeFileAtomic(const std::string& path, const std::string& data) {
	const std::string tmp = path + ".tmp";
	{
		std::ofstream f(std::filesystem::path(tmp), std::ios::binary | std::ios::trunc);
		if (!f) throw std::runtime_error("cannot write " + tmp);
		f.write(data.data(), static_cast<std::streamsize>(data.size()));
		f.flush();
		if (!f) throw std::runtime_error("write failed: " + tmp);
	}
	std::filesystem::rename(std::filesystem::path(tmp), std::filesystem::path(path));
}

} // namespace pnam
