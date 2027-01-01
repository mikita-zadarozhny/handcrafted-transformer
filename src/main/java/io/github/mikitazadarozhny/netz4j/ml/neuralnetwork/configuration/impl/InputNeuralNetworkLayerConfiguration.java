package io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.configuration.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.NoOp;
import io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.configuration.NeuralNetworkLayerConfiguration;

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
