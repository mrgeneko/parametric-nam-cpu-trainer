// SPDX-License-Identifier: MIT
// Small JSON reader/writer. Objects keep insertion order. NaN/Infinity are accepted and written as Python's json does.
#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace pnam {

class Json {
public:
	enum Type { Null, Bool, Number, String, Array, Object };
	Type type = Null;
	bool boolean = false;
	bool integer = false;
	double number = 0;
	std::string str;
	std::vector<Json> items;
	std::vector<std::pair<std::string, Json>> members;

	Json() = default;
	Json(bool b) : type(Bool), boolean(b) {}
	Json(int v) : type(Number), integer(true), number(v) {}
	Json(long v) : type(Number), integer(true), number(static_cast<double>(v)) {}
	Json(double v) : type(Number), number(v) {}
	Json(const char* s) : type(String), str(s) {}
	Json(std::string s) : type(String), str(std::move(s)) {}
	static Json array() { Json j; j.type = Array; return j; }
	static Json object() { Json j; j.type = Object; return j; }

	bool isNull() const { return type == Null; }
	const Json* find(const std::string& key) const;
	const Json& at(const std::string& key) const; // throws if absent
	Json& set(const std::string& key, Json v);
	Json& push(Json v) { items.push_back(std::move(v)); return *this; }
	double asNumber() const;      // number, or a numeric string
	const std::string& asString() const;
	std::string dump() const;     // compact
	static Json parse(const std::string& text);
};

std::string readFile(const std::string& path);
// write to a temporary file, then rename over `path`
void writeFileAtomic(const std::string& path, const std::string& data);

} // namespace pnam
