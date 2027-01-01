package io.github.mikitazadarozhny.netz4j.ml.neuralnetwork;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.ReLu;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.Sigmoid;
import io.github.mikitazadarozhny.netz4j.math.function.loss.impl.BinaryCrossEntropy;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class NeuralNetworkValidationTest {

    public static Stream<Arguments> getDimensionComparisonTestCases() {
        return Stream.of(
                Arguments.of(5, 1),
                Arguments.of(5, 4),
                Arguments.of(5, 6),
                Arguments.of(5, 10)
        );
    }

    @ParameterizedTest
    @MethodSource("getDimensionComparisonTestCases")
    void shouldThrow_whenBackwardPropagationVectorDimensionsDiffer(
            int outputLayerDimensions, int backwardPropagationVectorDimensions
    ) {
        // given
        NeuralNetwork network = NeuralNetwork.builder()
                .setSeed(42)
                .setLossFunction(new BinaryCrossEntropy())
                .setInputLayer(10)
                .addHiddenLayer(20, new ReLu())
                .setOutputLayer(outputLayerDimensions, new Sigmoid())
                .build();

        // when
        IllegalArgumentException exception = assertThrows(IllegalArgumentException.class,
                () -> network.backwardPropagation(Vector.zeros(backwardPropagationVectorDimensions)));

        // then
        assertEquals("Expected vector has %d dimensions, but the output layer has %d nodes."
                        .formatted(backwardPropagationVectorDimensions, outputLayerDimensions),
                exception.getMessage());
    }

    @Test
    void shouldThrow_whenNoInputLayerIsSet() {
        // given
        NeuralNetwork.Builder builder = NeuralNetwork.builder()
                .setLossFunction(new BinaryCrossEntropy())
                .addHiddenLayer(20, new ReLu())
                .setOutputLayer(5, new Sigmoid());

        // when
        IllegalArgumentException exception = assertThrows(IllegalArgumentException.class,
                builder::build);

        // then
        assertEquals("Input Layer Configuration is not set.", exception.getMessage());
    }

    @Test
    void shouldThrow_whenNoOutputLayerIsSet() {
        // given
        NeuralNetwork.Builder builder = NeuralNetwork.builder()
                .setLossFunction(new BinaryCrossEntropy())
                .setInputLayer(10)
                .addHiddenLayer(20, new ReLu());

        // when
        IllegalArgumentException exception = assertThrows(IllegalArgumentException.class,
                builder::build);

        // then
        assertEquals("Output Layer Configuration is not set.", exception.getMessage());
    }

    @Test
    void shouldThrow_whenNoLossFunctionIsSet() {
        // given
        NeuralNetwork.Builder builder = NeuralNetwork.builder()
                .setInputLayer(10)
                .addHiddenLayer(20, new ReLu())
                .setOutputLayer(5, new Sigmoid());

        // when
        IllegalArgumentException exception = assertThrows(IllegalArgumentException.class,
                builder::build);

        // then
        assertEquals("Loss Function is not set.", exception.getMessage());
    }

    @Test
    void shouldThrow_whenLossAndActivationFunctionsAreNotCompatible() {
        // given
        NeuralNetwork.Builder builder = NeuralNetwork.builder()
                .setInputLayer(10)
                .addHiddenLayer(20, new ReLu())
                .setOutputLayer(5, new ReLu())
                .setLossFunction(new BinaryCrossEntropy());

        // when
        IllegalArgumentException exception = assertThrows(IllegalArgumentException.class,
                builder::build);

        // then
        assertEquals("The loss function does not support this output activation.", exception.getMessage());
    }

    @Test
    void shouldNotThrow_whenLossAndActivationFunctionsAreCompatible() {
        // given
        NeuralNetwork.Builder builder = NeuralNetwork.builder()
                .setInputLayer(10)
                .addHiddenLayer(20, new ReLu())
                .setOutputLayer(5, new Sigmoid())
                .setLossFunction(new BinaryCrossEntropy());

        // when & then
        assertDoesNotThrow(builder::build);
    }
}
