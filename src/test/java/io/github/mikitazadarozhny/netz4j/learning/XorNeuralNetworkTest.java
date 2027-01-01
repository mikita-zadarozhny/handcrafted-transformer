package io.github.mikitazadarozhny.netz4j.learning;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.ReLu;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.Sigmoid;
import io.github.mikitazadarozhny.netz4j.math.function.loss.impl.BinaryCrossEntropy;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;
import io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.NeuralNetwork;

import static org.junit.jupiter.api.Assertions.assertEquals;

class XorNeuralNetworkTest {

    private static final double LEARNING_RATE = 0.1d;
    private static final int EPOCHS = 5000;

    @Test
    @Tag("learning")
    public void xor() {

        // given
        NeuralNetwork neuralNetwork = NeuralNetwork.builder()
                .setInputLayer(2)
                .addHiddenLayer(4, new ReLu())
                .setOutputLayer(1, new Sigmoid())
                .setLossFunction(new BinaryCrossEntropy())
                .setSeed(42)
                .build();

        Vector[] inputs = {
                Vector.of(new double[]{0, 0}),
                Vector.of(new double[]{0, 1}),
                Vector.of(new double[]{1, 0}),
                Vector.of(new double[]{1, 1})
        };

        Vector[] targets = {
                Vector.of(new double[]{0}),
                Vector.of(new double[]{1}),
                Vector.of(new double[]{1}),
                Vector.of(new double[]{0})
        };

        // learning
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            for (int i = 0; i < inputs.length; i++) {
                Vector actual = neuralNetwork.forwardPropagation(inputs[i]);
                neuralNetwork.computeLoss(targets[i], actual);
                neuralNetwork.backwardPropagation(targets[i]);
                neuralNetwork.updateParameters(LEARNING_RATE);
            }
        }

        // testing
        for (int i = 0; i < inputs.length; i++) {
            Vector prediction = neuralNetwork.forwardPropagation(inputs[i]);
            assertEquals(targets[i].get(0), prediction.get(0), 0.01d);
        }
    }
}
