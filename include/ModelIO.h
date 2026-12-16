
#pragma once

#include "MLP.h"
#include <string>

void saveModel(
    const MLP& model,
    const std::string& filename
);

void loadModel(
    MLP& model,
    const std::string& filename
);
