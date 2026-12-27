package org.mikita.ml.neuralnetwork.configuration;

import org.mikita.math.function.activation.ActivationFunction;

public interface NeuralNetworkLayerConfiguration {

    int getNodes();

    ActivationFunction getActivationFunction();
}
