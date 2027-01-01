package io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.configuration.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.configuration.NeuralNetworkLayerConfiguration;

public class OutputNeuralNetworkLayerConfiguration implements NeuralNetworkLayerConfiguration {

    private final int nodes;
    private final ActivationFunction activationFunction;

    public OutputNeuralNetworkLayerConfiguration(int nodes, ActivationFunction activationFunction) {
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
