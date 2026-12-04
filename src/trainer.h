// SPDX-License-Identifier: MIT
#pragma once
#include "options.h"

namespace pnam {
// param_train.main(): returns a process exit code
int train(Options opt);
// finish the current epoch and stop (open-ended runs); safe to call from a signal handler
void requestStop();
} // namespace pnam
