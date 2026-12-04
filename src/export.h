// SPDX-License-Identifier: MIT
// .param.nam: a SlimmableContainer of ParametricWaveNet submodels, as param_train.export_nam writes it.
#pragma once
#include <string>
#include <vector>

#include "engine.h"
#include "json.h"

namespace pnam {

Json exportNam(Engine& engine, const std::vector<std::vector<float>>& weights, const Json& datasetConfig,
               const std::vector<float>& input);

// model.param.nam + "best_lite" -> model.best_lite.param.nam
std::string namVariant(const std::string& output, const std::string& tag);

struct NamModel {
	std::vector<Layout> layouts;            // ascending width
	std::vector<std::vector<float>> weights;
	std::vector<std::string> paramNames;
	std::vector<double> paramDefaults;
};
// reads containers of skip-head models, schema_version 1 or 3 (knob encoder)
NamModel readNam(const std::string& path);

} // namespace pnam
