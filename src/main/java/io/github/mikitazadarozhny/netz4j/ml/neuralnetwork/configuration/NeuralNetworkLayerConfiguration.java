package io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.configuration;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;

public interface NeuralNetworkLayerConfiguration {

    int getNodes();

    ActivationFunction getActivationFunction();
}
