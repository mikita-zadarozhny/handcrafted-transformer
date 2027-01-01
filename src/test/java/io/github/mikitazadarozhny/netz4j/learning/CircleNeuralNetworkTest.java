package io.github.mikitazadarozhny.netz4j.learning;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.ReLu;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.Sigmoid;
import io.github.mikitazadarozhny.netz4j.math.function.loss.impl.BinaryCrossEntropy;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;
import io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.NeuralNetwork;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

class CircleNeuralNetworkTest {

    private static final double RADIUS_SQUARED = 0.7 * 0.7;
    private static final double LEARNING_RATE = 0.05d;
    private static final int TRAINING_SAMPLES = 200;
    private static final int EPOCHS = 500;
    private static final int TESTING_SAMPLES = 100;
    private static final double EXPECTED_ACCURACY = 0.95;

    private final Random random = new Random(42);

    @Test
    @Tag("learning")
    public void circle() {

        // given
        NeuralNetwork neuralNetwork = NeuralNetwork.builder()
                .setInputLayer(2)
                .addHiddenLayer(12, new ReLu())
                .addHiddenLayer(8, new ReLu())
                .setOutputLayer(1, new Sigmoid())
                .setLossFunction(new BinaryCrossEntropy())
                .setSeed(42)
                .build();

        Vector[] trainingInputs = new Vector[TRAINING_SAMPLES];
        Vector[] trainingTargets = new Vector[TRAINING_SAMPLES];

        generateDataSet(TRAINING_SAMPLES, trainingInputs, trainingTargets);

        Vector[] testingInputs = new Vector[TESTING_SAMPLES];
        Vector[] testingTargets = new Vector[TESTING_SAMPLES];

        generateDataSet(TESTING_SAMPLES, testingInputs, testingTargets);

        // training
        for (int epoch = 0; epoch < EPOCHS; epoch++) {

            for (int i = 0; i < TRAINING_SAMPLES; i++) {
                Vector prediction = neuralNetwork.forwardPropagation(trainingInputs[i]);
                neuralNetwork.computeLoss(trainingTargets[i], prediction);


                neuralNetwork.backwardPropagation(trainingTargets[i]);
                neuralNetwork.updateParameters(LEARNING_RATE);
            }
        }

        // testing
        int correct = 0;

        for (int i = 0; i < TESTING_SAMPLES; i++) {
            Vector prediction = neuralNetwork.forwardPropagation(testingInputs[i]);
            double predictedValue = prediction.get(0);
            double targetValue = testingTargets[i].get(0);

            if ((predictedValue >= 0.5 && targetValue == 1.0) || (predictedValue < 0.5 && targetValue == 0.0)) {
                correct++;
            }
        }
        double accuracy = (double) correct / TESTING_SAMPLES;

        assertTrue(accuracy >= EXPECTED_ACCURACY,
                () -> "Accuracy %.2f is below %.2f (seed 42)".formatted(accuracy, EXPECTED_ACCURACY));
    }

    private void generateDataSet(int numSamples, Vector[] inputs, Vector[] targets) {

        for (int i = 0; i < numSamples; i++) {
            double x = random.nextDouble() * 2.0 - 1.0;
            double y = random.nextDouble() * 2.0 - 1.0;
            boolean isInside = (x * x + y * y) < CircleNeuralNetworkTest.RADIUS_SQUARED;

            inputs[i] = Vector.of(new double[]{x, y});
            targets[i] = Vector.of(new double[]{isInside ? 1 : 0});
        }
    }
}
