package org.mikita.ml.neuralnetwork;

import org.junit.jupiter.api.Test;
import org.mikita.math.function.activation.impl.ReLu;
import org.mikita.math.function.activation.impl.Sigmoid;
import org.mikita.math.function.loss.impl.BinaryCrossEntropy;
import org.mikita.math.vector.Vector;

import java.util.Random;

class NeuralNetworkTest {

    @Test
    public void xor() {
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

        double learningRate = 0.1d;
        int epochs = 5000;

        for (int epoch = 0; epoch < epochs; epoch++) {
            double epochLoss = 0.0;

            for (int i = 0; i < inputs.length; i++) {
                Vector actual = neuralNetwork.forwardPropagation(inputs[i]);
                epochLoss += neuralNetwork.computeLoss(targets[i], actual);
                neuralNetwork.backwardPropagation(targets[i]);
                neuralNetwork.updateParameters(learningRate);
            }

            if (epoch % 1000 == 0) {
                System.out.printf("Epoch %d - Loss: %.6f%n", epoch, epochLoss / inputs.length);
            }
        }

        System.out.println("\nPredictions:");
        for (int i = 0; i < inputs.length; i++) {
            Vector prediction = neuralNetwork.forwardPropagation(inputs[i]);
            System.out.printf("Input: [%s, %s] -> Predicted: %.4f (Expected: %s)%n",
                    inputs[i].get(0), inputs[i].get(1),
                    prediction.get(0), targets[i].get(0));
        }
    }

    @Test
    public void circle() {
        NeuralNetwork neuralNetwork = NeuralNetwork.builder()
                .setInputLayer(2)
                .addHiddenLayer(12, new ReLu())
                .addHiddenLayer(8, new ReLu())
                .setOutputLayer(1, new Sigmoid())
                .setLossFunction(new BinaryCrossEntropy())
                .setSeed(42)
                .build();

        int numSamples = 200;
        Vector[] inputs = new Vector[numSamples];
        Vector[] targets = new Vector[numSamples];

        Random rand = new Random(123);
        double radiusSquared = 0.7 * 0.7;

        for (int i = 0; i < numSamples; i++) {
            double x = rand.nextDouble() * 2.0 - 1.0;
            double y = rand.nextDouble() * 2.0 - 1.0;
            boolean isInside = (x * x + y * y) < radiusSquared;

            inputs[i] = Vector.of(new double[]{x, y});
            targets[i] = Vector.of(new double[]{isInside ? 1 : 0});
        }

        double learningRate = 0.05d;
        int epochs = 500;

        for (int epoch = 0; epoch <= epochs; epoch++) {
            double epochLoss = 0.0;
            int correct = 0;

            for (int i = 0; i < numSamples; i++) {
                Vector prediction = neuralNetwork.forwardPropagation(inputs[i]);
                epochLoss += neuralNetwork.computeLoss(targets[i], prediction);

                double predVal = prediction.get(0);
                double targetVal = targets[i].get(0);
                if ((predVal >= 0.5 && targetVal == 1.0) || (predVal < 0.5 && targetVal == 0.0)) {
                    correct++;
                }

                neuralNetwork.backwardPropagation(targets[i]);
                neuralNetwork.updateParameters(learningRate);
            }

            if (epoch % 100 == 0) {
                double accuracy = (correct * 100.0) / numSamples;
                System.out.printf("Epoch %d - Loss: %.4f - Accuracy: %.1f%%%n",
                        epoch, epochLoss / numSamples, accuracy);
            }
        }
    }
}
