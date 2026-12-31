package org.mikita.ml.neuralnetwork;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.mikita.math.function.activation.impl.ReLu;
import org.mikita.math.function.activation.impl.Sigmoid;
import org.mikita.math.function.loss.impl.BinaryCrossEntropy;
import org.mikita.math.vector.Vector;

import java.util.stream.Stream;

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
    void shouldThrow_whenValidationFailsForBackwardPropagation(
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
}
