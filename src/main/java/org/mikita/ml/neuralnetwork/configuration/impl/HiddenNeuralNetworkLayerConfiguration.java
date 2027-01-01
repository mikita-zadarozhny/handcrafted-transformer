package org.mikita.ml.neuralnetwork.configuration.impl;

import org.mikita.math.function.activation.ActivationFunction;
import org.mikita.ml.neuralnetwork.configuration.NeuralNetworkLayerConfiguration;

public class HiddenNeuralNetworkLayerConfiguration implements NeuralNetworkLayerConfiguration {

    private final int nodes;
    private final ActivationFunction activationFunction;

    public HiddenNeuralNetworkLayerConfiguration(int nodes, ActivationFunction activationFunction) {
        this.nodes = nodes;
        this.activationFunction = activationFunction;
    }

    @Override
    public int getNodes() {
        return nodes;
    }

    @Override
    public ActivationFunction getActivationFunction() {
        return activationFunction;
    }
}
