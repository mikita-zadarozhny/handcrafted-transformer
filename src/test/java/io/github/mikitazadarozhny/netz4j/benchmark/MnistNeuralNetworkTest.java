package io.github.mikitazadarozhny.netz4j.benchmark;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.ReLu;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.Sigmoid;
import io.github.mikitazadarozhny.netz4j.math.function.loss.impl.BinaryCrossEntropy;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;
import io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.NeuralNetwork;

import java.io.IOException;

class MnistNeuralNetworkTest {

    private static final String MNIST_DATASET = System.getProperty("mnist.dir", "mnist-dataset");
    private static final String TRAINING_IMAGES = MNIST_DATASET + "/train-images-idx3-ubyte";
    private static final String TRAINING_LABELS = MNIST_DATASET + "/train-labels-idx1-ubyte";
    private static final String TESTING_IMAGES = MNIST_DATASET + "/t10k-images-idx3-ubyte";
    private static final String TESTING_LABELS = MNIST_DATASET + "/t10k-labels-idx1-ubyte";

    private static final int EPOCHS = 15;
    private static final double LEARNING_RATE = 0.15d;
    private static final double DECAY = 0.9d;
    private static final int SEED = 42;

    private static final int INPUT_LAYER_NODES = 784;
    private static final int HIDDEN_LAYER_1_NODES = 256;
    private static final int HIDDEN_LAYER_2_NODES = 128;
    private static final int OUTPUT_LAYER_NODES = 10;

    @Test
    @Tag("benchmark")
    @Disabled("manual-benchmark")
    public void mnist() throws IOException {

        // given
        MnistReader mnistReader = new MnistReader();
        NeuralNetwork network = NeuralNetwork.builder()
                .setSeed(SEED)
                .setLossFunction(new BinaryCrossEntropy())
                .setInputLayer(INPUT_LAYER_NODES)
                .addHiddenLayer(HIDDEN_LAYER_1_NODES, new ReLu())
                .addHiddenLayer(HIDDEN_LAYER_2_NODES, new ReLu())
                .setOutputLayer(OUTPUT_LAYER_NODES, new Sigmoid())
                .build();

        System.out.printf("Config: layers=%d-%d-%d-%d lr=%.2f decay=%.2f epochs=%d seed=%d%n",
                INPUT_LAYER_NODES, HIDDEN_LAYER_1_NODES, HIDDEN_LAYER_2_NODES,
                OUTPUT_LAYER_NODES, LEARNING_RATE, DECAY, EPOCHS, SEED);

        measureAccuracy("Baseline", mnistReader, network);

        // training
        double[][][] trainImages = mnistReader.loadImages(TRAINING_IMAGES);
        int[] trainLabels = mnistReader.loadLabels(TRAINING_LABELS);

        double learningRate = LEARNING_RATE;
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            double epochLoss = 0.0;
            long start = System.nanoTime();

            for (int i = 0; i < trainImages.length; i++) {
                double[][] image = trainImages[i];
                int label = trainLabels[i];

                Vector vectorizedImage = Vector.of(flatten(image));
                Vector prediction = network.forwardPropagation(vectorizedImage);
                Vector expected = Vector.zeros(10).set(label, 1);
                epochLoss += network.computeLoss(expected, prediction);
                network.backwardPropagation(expected);
                network.updateParameters(learningRate);

            }
            System.out.printf("Epoch %2d/%d - Loss: %.6f - %.1f s%n",
                    (epoch + 1), EPOCHS, epochLoss / trainImages.length, (System.nanoTime() - start) / 1e9);
            learningRate *= DECAY;
        }

        // testing
        measureAccuracy("Final", mnistReader, network);
    }

    private void measureAccuracy(String label, MnistReader mnistReader, NeuralNetwork network) throws IOException {
        double[][][] testImages = mnistReader.loadImages(TESTING_IMAGES);
        int[] testLabels = mnistReader.loadLabels(TESTING_LABELS);

        int correctPredictions = 0;
        for (int i = 0; i < testImages.length; i++) {
            double[][] image = testImages[i];

            Vector vectorizedImage = Vector.of(flatten(image));
            int prediction = argmax(network.forwardPropagation(vectorizedImage));

            if(prediction == testLabels[i]) {
                correctPredictions++;
            }
        }

        double accuracy = (correctPredictions / (double) testImages.length) * 100.0;
        System.out.printf("%s accuracy: %.2f%% (%d / %d)%n", label, accuracy, correctPredictions, testImages.length);
    }

    private int argmax(Vector vector) {
        int result = -1;
        double probability = 0;
        for (int i = 0; i < vector.getDimensions(); i++) {
            if (vector.get(i) > probability) {
                probability = vector.get(i);
                result = i;
            }
        }
        return result;
    }

    private double[] flatten(double[][] image) {
        int rows = image.length;
        int cols = image[0].length;
        double[] flat = new double[rows * cols];

        for (int r = 0; r < rows; r++) {
            System.arraycopy(image[r], 0, flat, r * cols, cols);
        }
        return flat;
    }
}
