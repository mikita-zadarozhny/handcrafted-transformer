package io.github.mikitazadarozhny.netz4j.benchmark;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.ReLu;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.SoftMax;
import io.github.mikitazadarozhny.netz4j.math.function.loss.LossFunction;
import io.github.mikitazadarozhny.netz4j.math.function.loss.impl.CategoricalCrossEntropy;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Tag;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.Sigmoid;
import io.github.mikitazadarozhny.netz4j.math.function.loss.impl.BinaryCrossEntropy;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;
import io.github.mikitazadarozhny.netz4j.ml.neuralnetwork.NeuralNetwork;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

class MnistNeuralNetworkTest {

    record MnistNeuralNetworkTestCase (
            String name, double learningRate, double decay, int epochs, int seed,
            String lossFunction, Map<String, Object> inputLayer, List<Map<String, Object>> hiddenLayers,
            Map<String, Object> outputLayer
    ) {
        @Override
        public String toString() {
            return name;
        }

        public ActivationFunction ofActivationFunctionName(String name) {
            return switch (name) {
                case "ReLU" -> new ReLu();
                case "Sigmoid" -> new Sigmoid();
                case "SoftMax" -> new SoftMax();
                default -> throw new IllegalStateException("Unexpected value: " + name);
            };
        }

        public LossFunction getLossFunction() {
            return switch (lossFunction) {
                case "BinaryCrossEntropy" -> new BinaryCrossEntropy();
                case "CategoricalCrossEntropy" -> new CategoricalCrossEntropy();
                default -> throw new IllegalStateException("Unexpected value: " + name);
            };
        }
    }

    private static final String MNIST_DATASET = System.getProperty("mnist.dir", "mnist-dataset");
    private static final String TRAINING_IMAGES = MNIST_DATASET + "/train-images-idx3-ubyte";
    private static final String TRAINING_LABELS = MNIST_DATASET + "/train-labels-idx1-ubyte";
    private static final String TESTING_IMAGES = MNIST_DATASET + "/t10k-images-idx3-ubyte";
    private static final String TESTING_LABELS = MNIST_DATASET + "/t10k-labels-idx1-ubyte";

    @Tag("benchmark")
    @Disabled("manual-benchmark")
    @MethodSource("provideMnistTestCase")
    @ParameterizedTest(name = "{index}: {0}")
    public void mnist(MnistNeuralNetworkTestCase testCase) throws IOException {

        // given
        MnistReader mnistReader = new MnistReader();
        NeuralNetwork network = buildNeuralNetwork(testCase);

        measureAccuracy("Baseline", mnistReader, network);

        // training
        double[][][] trainImages = mnistReader.loadImages(TRAINING_IMAGES);
        int[] trainLabels = mnistReader.loadLabels(TRAINING_LABELS);

        double learningRate = testCase.learningRate;
        for (int epoch = 0; epoch < testCase.epochs; epoch++) {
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
                    (epoch + 1), testCase.epochs, epochLoss / trainImages.length, (System.nanoTime() - start) / 1e9);
            learningRate *= testCase.decay;
        }

        // testing
        measureAccuracy("Final", mnistReader, network);
    }

    private static NeuralNetwork buildNeuralNetwork(MnistNeuralNetworkTestCase testCase) {
        NeuralNetwork.Builder networkBuilder = NeuralNetwork.builder()
                .setSeed(testCase.seed())
                .setLossFunction(testCase.getLossFunction())
                .setInputLayer((Integer) testCase.inputLayer.get("nodes"))
                .setOutputLayer((Integer) testCase.outputLayer.get("nodes"),
                        testCase.ofActivationFunctionName((String) testCase.outputLayer.get("activation")));

        for (Map<String, Object> hiddenLayer : testCase.hiddenLayers) {
            networkBuilder.addHiddenLayer((Integer) hiddenLayer.get("nodes"),
                    testCase.ofActivationFunctionName((String) hiddenLayer.get("activation")));
        }

        return networkBuilder.build();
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

    static Stream<MnistNeuralNetworkTestCase> provideMnistTestCase()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = MnistNeuralNetworkTestCase.class
                .getResourceAsStream("/tests/ml/benchmark/mnist.json")) {
            List<MnistNeuralNetworkTestCase> cases = mapper.readValue(is, new TypeReference<>() {
            });
            return cases.stream();
        }
    }
}
