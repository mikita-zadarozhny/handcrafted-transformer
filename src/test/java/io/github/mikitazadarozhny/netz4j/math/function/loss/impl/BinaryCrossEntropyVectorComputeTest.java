package io.github.mikitazadarozhny.netz4j.math.function.loss.impl;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.util.List;
import java.util.stream.Stream;

class BinaryCrossEntropyVectorComputeTest {

    private static final double TOLERANCE = 0.0001;

    record BinaryCrossEntropyVectorComputeTestCase(String name, double[] computeExpected,
                                                   double[] computeActual, double expected) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{index}: {0}")
    @MethodSource("provideBinaryCrossEntropyComputeTestCase")
    void shouldComputeBinaryCrossEntropy(BinaryCrossEntropyVectorComputeTestCase testCase) {
        BinaryCrossEntropy binaryCrossEntropy = new BinaryCrossEntropy();

        Vector computeExpectedVector = Vector.of(testCase.computeExpected());
        Vector computeActualVector = Vector.of(testCase.computeActual());

        double actual = binaryCrossEntropy.compute(computeExpectedVector, computeActualVector);

        Assertions.assertEquals(testCase.expected(), actual, TOLERANCE);
    }

    static Stream<BinaryCrossEntropyVectorComputeTestCase> provideBinaryCrossEntropyComputeTestCase()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = BinaryCrossEntropyVectorComputeTestCase.class
                .getResourceAsStream("/tests/math/function/loss/bce-vector-compute.json")) {
            List<BinaryCrossEntropyVectorComputeTestCase> cases = mapper.readValue(is, new TypeReference<>() {
            });
            return cases.stream();
        }
    }
}
