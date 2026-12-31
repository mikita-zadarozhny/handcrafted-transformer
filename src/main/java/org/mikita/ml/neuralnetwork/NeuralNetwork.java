package org.mikita.ml.neuralnetwork;

import org.mikita.math.function.activation.ActivationFunction;
import org.mikita.math.function.loss.LossFunction;
import org.mikita.math.matrix.Matrix;
import org.mikita.math.vector.Vector;
import org.mikita.ml.neuralnetwork.configuration.impl.HiddenNeuralNetworkLayerConfiguration;
import org.mikita.ml.neuralnetwork.configuration.impl.InputNeuralNetworkLayerConfiguration;
import org.mikita.ml.neuralnetwork.configuration.NeuralNetworkLayerConfiguration;
import org.mikita.ml.neuralnetwork.configuration.impl.OutputNeuralNetworkLayerConfiguration;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class NeuralNetwork {

    public static class Builder {

        private InputNeuralNetworkLayerConfiguration inputLayerConfiguration;
        private final List<HiddenNeuralNetworkLayerConfiguration> hiddenLayerConfigurations;
        private OutputNeuralNetworkLayerConfiguration outputLayerConfiguration;
        private LossFunction lossFunction;
        private int seed;

        private Builder() {
            hiddenLayerConfigurations = new ArrayList<>();
        }

        public Builder setInputLayer(int nodes) {
            this.inputLayerConfiguration = new InputNeuralNetworkLayerConfiguration(nodes);
            return this;
        }

        public Builder addHiddenLayer(int nodes, ActivationFunction activationFunction) {
            HiddenNeuralNetworkLayerConfiguration hiddenLayerConfiguration
                    = new HiddenNeuralNetworkLayerConfiguration(nodes, activationFunction);

            this.hiddenLayerConfigurations.add(hiddenLayerConfiguration);
            return this;
        }

        public Builder setOutputLayer(int nodes, ActivationFunction activationFunction) {
            this.outputLayerConfiguration = new OutputNeuralNetworkLayerConfiguration(nodes, activationFunction);
            return this;
        }

        public Builder setLossFunction(LossFunction lossFunction) {
            this.lossFunction = lossFunction;
            return this;
        }

        public Builder setSeed(int seed) {
            this.seed = seed;
            return this;
        }

        public NeuralNetwork build() {
            ArrayList<NeuralNetworkLayerConfiguration> layers = new ArrayList<>(hiddenLayerConfigurations);
            layers.addFirst(inputLayerConfiguration);
            layers.addLast(outputLayerConfiguration);
            return new NeuralNetwork(layers.toArray(new NeuralNetworkLayerConfiguration[]{}), lossFunction, seed);
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    private final NeuralNetworkLayerConfiguration[] layerConfigurations;
    private final int outputLayerIndex;
    private final int totalLayers;
    private final LossFunction lossFunction;

    private final int seed;

    private final Vector[] z;
    private final Matrix[] w;
    private final Vector[] b;
    private final Vector[] a;

    private final Vector[] dB;
    private final Matrix[] dW;

    private NeuralNetwork(NeuralNetworkLayerConfiguration[] layerConfigurations, LossFunction lossFunction, int seed) {
        this.layerConfigurations = layerConfigurations;
        this.outputLayerIndex = layerConfigurations.length - 1;
        this.totalLayers = layerConfigurations.length;
        this.lossFunction = lossFunction;
        this.seed = seed;

        this.z = new Vector[totalLayers];
        this.w = new Matrix[totalLayers];
        this.b = new Vector[totalLayers];
        this.a = new Vector[totalLayers];

        this.dB = new Vector[totalLayers];
        this.dW = new Matrix[totalLayers];

        Random random = new Random(seed);
        int previousLayerNodes = layerConfigurations[0].getNodes();
        // z, w, b, and a should be null for input layer
        for (int l = 1; l < totalLayers; l++) {

            int currentLayerNodes = layerConfigurations[l].getNodes();
            z[l] = Vector.zeros(currentLayerNodes);
            b[l] = Vector.zeros(currentLayerNodes);
            a[l] = Vector.zeros(currentLayerNodes);

            dB[l] = Vector.zeros(currentLayerNodes);
            dW[l] = Matrix.zeros(currentLayerNodes, previousLayerNodes);

            // initial weights
            double scale = Math.sqrt(2.0 / previousLayerNodes);
            double[][] weightMatrix = new double[currentLayerNodes][previousLayerNodes];
            for(int i = 0; i < currentLayerNodes; i++) {
                for (int j = 0; j < previousLayerNodes; j++) {
                    weightMatrix[i][j] = random.nextGaussian() * scale;
                }
            }
            w[l] = Matrix.of(weightMatrix);

            previousLayerNodes = currentLayerNodes;
        }
    }

    public Vector forwardPropagation(Vector input) {

        // to enable backward propagation
        a[0] = input;

        Vector previousLayerOutput = input;

        // totalLayer - 1 = totalLayers without input layer
        for (int l = 1; l < totalLayers; l++) {
            NeuralNetworkLayerConfiguration layerConfiguration = layerConfigurations[l];

            // Z[l] = W[l] * A[l-1] + b[l]
            z[l] = w[l].multiply(previousLayerOutput).add(b[l]);
            a[l] = layerConfiguration.getActivationFunction().compute(z[l]);

            // setting activation result as input for the next layer
            previousLayerOutput = a[l];
        }

        return previousLayerOutput;
    }

    public double computeLoss(Vector expected, Vector actual) {
        return lossFunction.compute(expected, actual);
    }

    public void backwardPropagation(Vector expected) {
        validateBackwardPropagation(expected);
        Vector dL_dZ = Vector.zeros(layerConfigurations[outputLayerIndex].getNodes());

        Matrix.BulkUpdate dWBulkUpdate = dW[outputLayerIndex].bulkUpdate();
        for (int i = 0; i < dL_dZ.getDimensions(); i++) {
            double dL_dA = lossFunction.derivative(expected.get(i), a[outputLayerIndex].get(i));
            double dA_dZ = layerConfigurations[outputLayerIndex].getActivationFunction()
                    .derivative(z[outputLayerIndex].get(i));

            dL_dZ = dL_dZ.set(i, dL_dA * dA_dZ);

            // i - node of a current layer
            // j - node of a previous layer
            // dL_dB[L][i] = dL_dA[L][i] * dA[L][i]_dZ[L][i] * dZ[L][i]_dB[L][i]
            // where dZ_dB[L][i] = 1
            dB[outputLayerIndex] = dB[outputLayerIndex].set(i, dL_dZ.get(i));
            for (int j = 0; j < layerConfigurations[outputLayerIndex - 1].getNodes(); j++) {
                // dL_dW[L][i][j] = dL_dA[L][i] * dA[L][i]_dZ[L][i] * dZ[L][i]_dW[L][i][j]
                dWBulkUpdate.set(i, j, dL_dZ.get(i) * a[outputLayerIndex - 1].get(j));
            }
        }
        dW[outputLayerIndex] = dWBulkUpdate.apply();

        for (int l = outputLayerIndex - 1; l > 0; l--) {
            Vector dL_dZPrev = Vector.zeros(layerConfigurations[l].getNodes());

            dWBulkUpdate = dW[l].bulkUpdate();

            for (int i = 0; i < layerConfigurations[l].getNodes(); i++) {
                double dL_dA = 0.0d;

                // i - node of a current layer
                // j - node of a previous layer
                // k - node of a next layer
                // dL_dA[L-1][i] = ∑[over all k](dL_dA[L][k] * dA[L][k]_dZ[L][k] * dZ[L][k]_dA[L-1][i])
                // where dZ[L][k]_dA[L-1][i] = W[L][k][i]
                for (int k = 0; k < layerConfigurations[l + 1].getNodes(); k++) {
                    dL_dA += dL_dZ.get(k) * w[l + 1].get(k, i);
                }

                double dA_dZ = layerConfigurations[l].getActivationFunction().derivative(z[l].get(i));
                dL_dZPrev = dL_dZPrev.set(i, dL_dA * dA_dZ);

                // dL_dB[L-1][i] = ∑[over all k](dL_dA[L][k] * dA[L][k]_dZ[L][k] * dZ[L][k]_dA[L-1][i]) *
                // * dA[L-1][i]_dZ[L-1][i] * dZ[L-1][i]_dB[L-1][i]
                // where dZ[L-1][i]_dB[L-1][i] = 1
                dB[l] = dB[l].set(i, dL_dZPrev.get(i));
                for (int j = 0; j < layerConfigurations[l - 1].getNodes(); j++) {
                    dWBulkUpdate.set(i, j, dL_dZPrev.get(i) * a[l - 1].get(j));
                }
            }
            dW[l] = dWBulkUpdate.apply();

            dL_dZ = dL_dZPrev;
        }
    }

    private void validateBackwardPropagation(Vector expected) {
        int outputNodes = layerConfigurations[outputLayerIndex].getNodes();

        if(expected.getDimensions() != outputNodes) {
            throw new IllegalArgumentException("Expected vector has %d dimensions, but the output layer has %d nodes."
                    .formatted(expected.getDimensions(), outputNodes));
        }
    }

    public void updateParameters(double learningRate) {
        for (int l = 1; l < totalLayers; l++) {
            Matrix.BulkUpdate wBulkUpdate = w[l].bulkUpdate();
            for (int i = 0; i < layerConfigurations[l].getNodes(); i++) {
                b[l] = b[l].set(i, b[l].get(i) - dB[l].get(i) * learningRate);
                for (int j = 0; j < layerConfigurations[l - 1].getNodes(); j++) {
                    wBulkUpdate.set(i, j, w[l].get(i, j) - dW[l].get(i, j) * learningRate);
                }
            }
            w[l] = wBulkUpdate.apply();
        }
    }
}
