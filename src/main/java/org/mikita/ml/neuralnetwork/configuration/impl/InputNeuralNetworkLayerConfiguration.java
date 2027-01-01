package org.mikita.ml.neuralnetwork.configuration.impl;

import org.mikita.math.function.activation.ActivationFunction;
import org.mikita.math.function.activation.impl.NoOp;
import org.mikita.ml.neuralnetwork.configuration.NeuralNetworkLayerConfiguration;

public class InputNeuralNetworkLayerConfiguration implements NeuralNetworkLayerConfiguration {

    private final int nodes;
    private final ActivationFunction activationFunction;

    public InputNeuralNetworkLayerConfiguration(int nodes) {
        this.nodes = nodes;
        this.activationFunction = new NoOp();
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
