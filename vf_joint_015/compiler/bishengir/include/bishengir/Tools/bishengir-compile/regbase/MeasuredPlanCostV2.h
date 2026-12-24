// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Whole-kernel measured plan ranking. No target timing constants are embedded.
#ifndef VF_MEASURED_PLAN_COST_V2_H
#define VF_MEASURED_PLAN_COST_V2_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace vf::measured_v2 {
namespace detail {
using Object = llvm::json::Object;
using Value = llvm::json::Value;
using Array = llvm::json::Array;
inline constexpr const char *Features[] = {
    "ub_read_bytes", "ub_write_bytes", "vf_calls", "sync_count",
    "critical_path_alu", "critical_path_sfu", "cast_count", "reduce_count",
    "v2s_count", "peak_live_vector_bytes", "peak_ub_bytes", "loop_iterations",
    "tail_fraction", "program_count", "core_loop_iterations", "compute_ops"};
inline constexpr size_t Width = 32;
inline constexpr double Admission = 0.02;

struct Check {
  std::string reason;
  bool operator()(bool ok, llvm::StringRef text) {
    if (!ok && reason.empty()) reason = text.str();
    return ok;
  }
};

inline bool shaOK(llvm::StringRef s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}
inline std::string sha256(llvm::StringRef bytes) {
  auto h = llvm::SHA256::hash(llvm::ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size()));
  std::string result;
  for (uint8_t b : h) {
    result += "0123456789abcdef"[b >> 4];
    result += "0123456789abcdef"[b & 15];
  }
  return result;
}
inline llvm::Expected<std::string> readFile(llvm::StringRef path) {
  std::ifstream input(path.str(), std::ios::binary);
  if (!input) return llvm::createStringError(std::errc::io_error,
                                            "cannot read evidence: %s", path.str().c_str());
  std::string bytes((std::istreambuf_iterator<char>(input)), {});
  if (input.bad()) return llvm::createStringError(std::errc::io_error, "evidence read failed");
  return bytes;
}
inline llvm::Expected<std::string> fileHash(llvm::StringRef path) {
  std::ifstream input(path.str(), std::ios::binary);
  if (!input) return llvm::createStringError(std::errc::io_error, "cannot read proof: %s", path.str().c_str());
  llvm::SHA256 h;
  std::array<char, 65536> block;
  while (input) {
    input.read(block.data(), block.size());
    if (input.gcount()) h.update(llvm::StringRef(block.data(), input.gcount()));
  }
  if (input.bad()) return llvm::createStringError(std::errc::io_error, "proof read failed");
  std::string out;
  for (uint8_t b : h.final()) { out += "0123456789abcdef"[b >> 4]; out += "0123456789abcdef"[b & 15]; }
  return out;
}
inline llvm::Error verifyProofBindings(const Object &root) {
  auto bindings = root.getObject("proof_bindings"); auto manifest = root.getString("training_manifest");
  if (!bindings || bindings->empty() || !manifest || !bindings->get(*manifest))
    return llvm::createStringError(std::errc::invalid_argument, "profile proof bindings missing");
  for (const auto &kv : *bindings) {
    auto expected = kv.second.getAsString();
    if (!expected || !shaOK(*expected)) return llvm::createStringError(std::errc::invalid_argument, "invalid proof SHA");
    auto actual = fileHash(kv.first); if (!actual) return actual.takeError();
    if (*actual != *expected) return llvm::createStringError(std::errc::invalid_argument, "profile proof changed: %s", kv.first.str().c_str());
  }
  return llvm::Error::success();
}
inline bool str(const Object &o, llvm::StringRef key, std::string &out, Check &c) {
  auto value = o.getString(key);
  if (!c(bool(value), "missing/non-string field: " + key.str())) return false;
  out = value->str();
  return true;
}
inline bool number(const Value *v, double &out, Check &c) {
  if (!c(v != nullptr, "missing numeric value")) return false;
  auto n = v->getAsNumber();
  if (!c(bool(n) && std::isfinite(*n), "nonfinite/non-numeric value")) return false;
  out = *n; return true;
}
inline bool number(const Object &o, llvm::StringRef key, double &out, Check &c) {
  return number(o.get(key), out, c);
}
inline bool truth(const Object &o, llvm::StringRef key, bool expected) {
  auto b = o.getBoolean(key); return b && *b == expected;
}

// Structural equality without relying on object iteration order. The profile
// self digest is independently checked against lossless JSON below.
inline bool equal(const Value &, const Value &);
inline bool equalObject(const Object &x, const Object &y) {
  if (x.size() != y.size()) return false;
  for (const auto &kv : x) {
    auto p = y.get(kv.first); if (!p || !equal(kv.second, *p)) return false;
  }
  return true;
}
inline bool equal(const Value &a, const Value &b) {
  if (auto x = a.getAsObject()) {
    auto y = b.getAsObject(); return y && equalObject(*x, *y);
  }
  if (auto x = a.getAsArray()) {
    auto y = b.getAsArray(); if (!y || x->size() != y->size()) return false;
    for (size_t i = 0; i < x->size(); ++i) if (!equal((*x)[i], (*y)[i])) return false;
    return true;
  }
  if (auto x = a.getAsString()) { auto y = b.getAsString(); return y && *x == *y; }
  if (auto x = a.getAsBoolean()) { auto y = b.getAsBoolean(); return y && *x == *y; }
  if (auto x = a.getAsInteger()) { auto y = b.getAsInteger(); if (y) return *x == *y; }
  if (auto x = a.getAsNumber()) { auto y = b.getAsNumber(); return y && *x == *y; }
  return a.kind() == Value::Null && b.kind() == Value::Null;
}

// Official fit_manifest writes Python JSON numeric/string lexemes. Preserve
// those lexemes so shortest-float formatting cannot change the profile digest
// between LLVM versions. Only whitespace/order are normalized; deliberately
// reject noncanonical re-encodings instead of accepting an unchecked digest.
class LosslessCanonical {
  llvm::StringRef source;
  size_t pos = 0;
  bool ok = true;
  void ws() { while (pos < source.size() && (source[pos] == ' ' || source[pos] == '\n' || source[pos] == '\r' || source[pos] == '\t')) ++pos; }
  std::string quoted() {
    size_t start = pos++;
    while (pos < source.size()) {
      if (source[pos] == '\\') { pos += 2; continue; }
      if (source[pos++] == '"') return source.substr(start, pos - start).str();
    }
    ok = false; return {};
  }
  std::string value(bool root = false) {
    ws(); if (pos >= source.size()) { ok = false; return {}; }
    char ch = source[pos];
    if (ch == '"') return quoted();
    if (ch == '{') {
      ++pos; ws(); std::map<std::string, std::pair<std::string, std::string>> members;
      while (pos < source.size() && source[pos] != '}') {
        if (source[pos] != '"') { ok = false; return {}; }
        std::string rawKey = quoted();
        auto parsed = llvm::json::parse(rawKey);
        if (!parsed) { llvm::consumeError(parsed.takeError()); ok = false; return {}; }
        auto text = parsed->getAsString();
        if (!text) { ok = false; return {}; }
        std::string key = text->str(); ws();
        if (pos >= source.size() || source[pos++] != ':') { ok = false; return {}; }
        auto rawValue = value();
        if (!ok || !members.emplace(key, std::make_pair(rawKey, rawValue)).second) { ok = false; return {}; }
        ws();
        if (pos < source.size() && source[pos] == ',') { ++pos; ws(); }
        else break;
      }
      if (pos >= source.size() || source[pos++] != '}') { ok = false; return {}; }
      std::string out = "{";
      bool first = true;
      for (const auto &kv : members) {
        if (root && kv.first == "profile_sha256") continue;
        if (!first) out += ','; first = false;
        out += kv.second.first + ":" + kv.second.second;
      }
      return out + "}";
    }
    if (ch == '[') {
      ++pos; ws(); std::string out = "["; bool first = true;
      while (pos < source.size() && source[pos] != ']') {
        if (!first) out += ','; first = false; out += value(); ws();
        if (pos < source.size() && source[pos] == ',') { ++pos; ws(); }
        else break;
      }
      if (pos >= source.size() || source[pos++] != ']') { ok = false; return {}; }
      return out + "]";
    }
    size_t start = pos;
    while (pos < source.size() && source[pos] != ',' && source[pos] != '}' && source[pos] != ']' && source[pos] != ' ' && source[pos] != '\n' && source[pos] != '\r' && source[pos] != '\t') ++pos;
    if (start == pos) ok = false;
    return source.substr(start, pos - start).str();
  }
public:
  explicit LosslessCanonical(llvm::StringRef s) : source(s) {}
  llvm::Expected<std::string> run() {
    // The LLVM parser must accept the entire source first, including UTF-8 and
    // numeric syntax. This scanner does not pretend to be a second JSON parser.
    auto parsed = llvm::json::parse(source);
    if (!parsed) return parsed.takeError();
    if (!parsed->getAsObject()) return llvm::createStringError(std::errc::invalid_argument, "profile root must be object");
    std::string out = value(true); ws();
    if (!ok || pos != source.size()) return llvm::createStringError(std::errc::invalid_argument, "noncanonical/duplicate JSON fields");
    return out;
  }
};

inline bool identity(const Object &o, Check &c) {
  const char *keys[] = {"target", "compiler_source_sha256", "frontend", "cann", "common_flags", "feature_version", "candidate_generator_version"};
  if (!c(o.size() == 7, "identity fields mismatch")) return false;
  for (const char *key : keys) if (!c(o.get(key) != nullptr, "identity fields mismatch")) return false;
  for (const char *key : {"target", "frontend", "cann", "candidate_generator_version"}) {
    std::string s; if (!str(o, key, s, c) || !c(!s.empty(), "empty identity")) return false;
  }
  std::string hash, version;
  if (!str(o, "compiler_source_sha256", hash, c) || !c(shaOK(hash), "compiler identity missing") ||
      !str(o, "feature_version", version, c) || !c(version == "whole-kernel-execution-features-v2", "feature version mismatch")) return false;
  auto flags = o.getObject("common_flags");
  return c(flags && !flags->empty(), "common flags missing");
}
inline bool domainKey(const Object &o, std::string &key, Check &c) {
  const std::pair<const char *, std::set<std::string>> domains[] = {
    {"class", {"elementwise", "mixed_precision", "reduction", "fanout", "memory", "cube_vector"}},
    {"dtype", {"f16", "bf16", "f32", "mixed"}}, {"mask", {"full", "tail", "mixed"}},
    {"reduction", {"none", "sum", "max", "sum_max", "other"}},
    {"schedule", {"serial", "interleaved", "staged"}}};
  if (!c(o.size() == 5, "domain fields mismatch")) return false;
  key.clear();
  for (const auto &d : domains) {
    std::string v; if (!str(o, d.first, v, c) || !c(d.second.count(v), "unknown domain")) return false;
    if (!key.empty()) key += '|'; key += v;
  }
  return true;
}
inline bool features(const Object &o, std::array<double, 16> &out, Check &c) {
  if (!c(o.size() == 16, "feature fields mismatch")) return false;
  for (size_t i = 0; i < 16; ++i) {
    auto v = o.get(Features[i]);
    if (!number(v, out[i], c) || !c(out[i] >= 0, "value below minimum")) return false;
    if (i == 12) { if (!c(out[i] <= 1, "tail fraction > 1")) return false; }
    else {
      auto n = v->getAsInteger();
      if (!c((n && *n >= 0) || (out[i] < 9223372036854775808.0 && std::floor(out[i]) == out[i]), "fractional/overflow count")) return false;
    }
  }
  return c(out[13] >= 1, "no programs");
}
struct Plan {
  std::string id, binary, code;
  int64_t transforms = 0;
  const Object *launch = nullptr;
  std::array<double, 16> x;
};
inline bool parsePlan(const Object &o, Plan &p, Check &c) {
  auto n = o.getInteger("transform_count");
  if (!str(o, "id", p.id, c) || !c(!p.id.empty(), "plan ID missing") ||
      !str(o, "executed_binary_sha256", p.binary, c) || !c(shaOK(p.binary), "binary SHA missing") ||
      !str(o, "executable_code_sha256", p.code, c) || !c(shaOK(p.code), "code SHA missing") ||
      !c(n && *n >= 0, "transform count")) return false;
  p.transforms = *n; p.launch = o.getObject("launch_signature");
  if (!c(p.launch && !p.launch->empty(), "plan launch missing")) return false;
  auto f = o.getObject("features"); if (!c(f != nullptr, "feature fields mismatch") || !features(*f, p.x, c)) return false;
  auto e = o.getObject("feature_evidence"); auto u = e ? e->getArray("unknown_features") : nullptr;
  if (!c(e && truth(*e, "execution_weighted", true) && truth(*e, "loop_multiplicity_verified", true) && u && u->empty(), "unknown/unweighted features")) return false;
  return c(truth(o, "semantic_gate", true) && truth(o, "resource_gate", true), "semantic/resource gate not passed");
}
struct Model {
  std::array<double, Width> means, scales, beta, minimum, maximum;
  double intercept = 0, e95 = 0;
};
inline bool parseModel(const Object &o, Model &m, Check &c) {
  const std::pair<const char *, std::array<double, Width> *> fields[] = {
    {"means", &m.means}, {"scales", &m.scales}, {"coefficients", &m.beta}, {"minimum", &m.minimum}, {"maximum", &m.maximum}};
  for (const auto &field : fields) {
    auto a = o.getArray(field.first); if (!c(a && a->size() == Width, "coefficient dimension")) return false;
    for (size_t j = 0; j < Width; ++j) if (!number(&(*a)[j], (*field.second)[j], c)) return false;
  }
  for (size_t j = 0; j < Width; ++j) if (!c(m.scales[j] > 0, "invalid scale") || !c(m.minimum[j] <= m.maximum[j], "invalid domain range")) return false;
  double dev, cal;
  return number(o, "intercept", m.intercept, c) && number(o, "e95", m.e95, c) && c(m.e95 >= 0, "negative E95") &&
         number(o, "development_cases", dev, c) && number(o, "calibration_cases", cal, c) && c(dev >= 40 && cal >= 20, "insufficient profile evidence");
}
inline bool profileBody(const Object &o, const Object &expected, Check &c) {
  std::string schema, layout;
  if (!identity(expected, c) || !str(o, "schema", schema, c) || !c(schema == "measured-plan-cost-v2", "profile schema") ||
      !str(o, "feature_layout", layout, c) || !c(layout == "p0_then_candidate_minus_p0", "feature layout")) return false;
  auto id = o.getObject("identity");
  if (!c(id != nullptr, "profile identity missing") || !identity(*id, c) || !c(equalObject(*id, expected), "profile identity mismatch")) return false;
  auto names = o.getArray("features"); if (!c(names && names->size() == 16, "profile features")) return false;
  for (size_t i = 0; i < 16; ++i) { auto n = (*names)[i].getAsString(); if (!c(n && *n == Features[i], "profile features")) return false; }
  double threshold;
  if (!number(o, "admission_threshold", threshold, c) || !c(threshold == Admission, "admission threshold changed")) return false;
  auto classes = o.getObject("classes"); if (!c(classes != nullptr, "classes missing")) return false;
  for (const auto &kv : *classes) {
    auto cls = kv.second.getAsObject(); Model model;
    if (!c(cls != nullptr, "model malformed") || !parseModel(*cls, model, c)) return false;
  }
  return true;
}

inline Object fallback(llvm::StringRef why) {
  return Object{{"schema", "measured-plan-decision-v2"}, {"selected", "P0"}, {"reason", why.str()}, {"candidates", Array{}}};
}

// Common decision kernel. Production callers enter through loadProfile/select.
// Native numerical tests deliberately call this with explicit synthetic input.
inline Object selectParsed(const Object &profile, const Object &request) {
  Check c; auto expected = request.getObject("identity");
  if (!c(expected != nullptr, "request identity missing") || !profileBody(profile, *expected, c)) return fallback(c.reason);
  auto domain = request.getObject("domain"); std::string key;
  if (!c(domain != nullptr, "domain missing") || !domainKey(*domain, key, c)) return fallback(c.reason);
  auto classes = profile.getObject("classes"); auto cls = classes->getObject(key);
  if (!c(cls != nullptr, "unqualified domain")) return fallback(c.reason);
  Model model; if (!parseModel(*cls, model, c)) return fallback(c.reason);
  auto baseline = request.getObject("p0"); Plan p0;
  if (!c(baseline != nullptr, "P0 missing") || !parsePlan(*baseline, p0, c) || !c(p0.id == "P0" && p0.transforms == 0, "P0 identity")) return fallback(c.reason);
  auto candidates = request.getArray("candidates");
  if (!c(candidates && candidates->size() <= 5, "candidate budget")) return fallback(c.reason);
  std::set<std::string> ids;
  std::vector<const Object *> ordered;
  for (const Value &v : *candidates) {
    auto o = v.getAsObject(); std::string id;
    if (!c(o != nullptr, "candidate malformed") || !str(*o, "id", id, c) || !c(id != "P0" && ids.insert(id).second, "duplicate candidate ID")) return fallback(c.reason);
    if (!c(bool(o->getInteger("transform_count")), "transform count")) return fallback(c.reason);
    ordered.push_back(o);
  }
  std::sort(ordered.begin(), ordered.end(), [](const Object *a, const Object *b) {
    auto ta = *a->getInteger("transform_count"), tb = *b->getInteger("transform_count");
    return ta != tb ? ta < tb : *a->getString("id") < *b->getString("id");
  });
  std::set<std::string> seen{p0.binary};
  Object result = fallback("no qualified candidate"); Array rows;
  bool found = false; double best = 0; Plan winner;
  for (const Object *o : ordered) {
    Check pc; Plan p;
    Object row{{"id", o->getString("id")->str()}, {"accepted", false}};
    bool valid = parsePlan(*o, p, pc);
    if (valid) valid = pc(equalObject(*p.launch, *p0.launch) && p.x[13] == p0.x[13], "candidate launch changed");
    if (valid) valid = pc(seen.insert(p.binary).second, "identical executed binary");
    std::array<double, Width> x{};
    if (valid) {
      for (size_t j = 0; j < 16; ++j) { x[j] = p0.x[j]; x[16+j] = p.x[j] - p0.x[j]; }
      for (size_t j = 0; j < Width; ++j)
        if (!pc(x[j] >= model.minimum[j] && x[j] <= model.maximum[j], "outside measured feature range")) { valid = false; break; }
    }
    if (valid) {
      // Deliberately match Python's sum(products), then add intercept. Do not
      // use fast-math or FMA contraction in the predictor build.
      double sum = 0;
      for (size_t j = 0; j < Width; ++j) sum += model.beta[j] * (x[j] - model.means[j]) / model.scales[j];
      double gain = model.intercept + sum, lower = gain - model.e95;
      if (std::isfinite(gain) && std::isfinite(lower)) {
        row["predicted_gain"] = gain; row["e95"] = model.e95; row["lower_gain"] = lower;
      }
      valid = pc(std::isfinite(gain) && gain < 1, "invalid predicted relative gain") && pc(lower > Admission, "insufficient conservative gain");
      if (valid) {
        row["accepted"] = true; row["reason"] = "qualified";
        if (!found || gain > best || (gain == best && (p.transforms < winner.transforms || (p.transforms == winner.transforms && p.id < winner.id)))) {
          found = true; best = gain; winner = p;
        }
      }
    }
    if (!valid) row["reason"] = pc.reason;
    rows.push_back(std::move(row));
  }
  result["candidates"] = std::move(rows);
  result["domain"] = key;
  if (auto hash = profile.getString("profile_sha256")) result["profile_sha256"] = hash->str();
  if (found) {
    result["selected"] = winner.id; result["reason"] = "qualified measured plan";
    result["executable_code_sha256"] = winner.code;
  }
  return result;
}
} // namespace detail

#include "MeasuredClassPlanCostV3.inc"

class LoadedProfile {
  llvm::json::Object data;
  explicit LoadedProfile(llvm::json::Object &&d) : data(std::move(d)) {}
  friend llvm::Expected<LoadedProfile> loadProfile(llvm::StringRef, const llvm::json::Object &);
  friend llvm::json::Object select(const LoadedProfile &, const llvm::json::Object &);
public:
  LoadedProfile(LoadedProfile &&) = default;
  LoadedProfile &operator=(LoadedProfile &&) = default;
  LoadedProfile(const LoadedProfile &) = delete;
};

inline llvm::Expected<LoadedProfile> loadProfile(llvm::StringRef path, const llvm::json::Object &expectedIdentity) {
  auto bytes = detail::readFile(path); if (!bytes) return bytes.takeError();
  auto parsed = llvm::json::parse(*bytes); if (!parsed) return parsed.takeError();
  auto root = parsed->getAsObject(); detail::Check c;
  if (!c(root != nullptr, "profile root must be object")) return llvm::createStringError(std::errc::invalid_argument, "%s", c.reason.c_str());
  auto origin = root->getString("origin");
  if (!c(origin && *origin == "measured-hardware" && detail::truth(*root, "test_only", false), "production rejects unmeasured/test provenance") ||
      !c(detail::truth(*root, "production_ready", true), "profile not production ready") ||
      !detail::profileBodyAny(*root, expectedIdentity, c))
    return llvm::createStringError(std::errc::invalid_argument, "%s", c.reason.c_str());
  auto canonical = detail::LosslessCanonical(*bytes).run(); if (!canonical) return canonical.takeError();
  auto hash = root->getString("profile_sha256");
  if (!c(hash && detail::shaOK(*hash) && detail::sha256(*canonical) == *hash, "profile checksum"))
    return llvm::createStringError(std::errc::invalid_argument, "%s", c.reason.c_str());
  if (auto error = detail::verifyProofBindings(*root)) return std::move(error);
  return LoadedProfile(std::move(*root));
}

inline llvm::json::Object select(const LoadedProfile &profile, const llvm::json::Object &request) {
  return detail::selectAnyParsed(profile.data, request);
}
} // namespace vf::measured_v2
#endif
