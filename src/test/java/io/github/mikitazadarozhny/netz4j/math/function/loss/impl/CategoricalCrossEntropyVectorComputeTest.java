package io.github.mikitazadarozhny.netz4j.math.function.loss.impl;

import io.github.mikitazadarozhny.netz4j.math.vector.Vector;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.util.List;
import java.util.stream.Stream;

class CategoricalCrossEntropyVectorComputeTest {

    private static final double TOLERANCE = 0.0001;

    record CategoricalCrossEntropyVectorComputeTestCase(String name, double[] computeExpected,
                                                        double[] computeActual, double expected) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{index}: {0}")
    @MethodSource("provideCategoricalCrossEntropyComputeTestCase")
    void shouldComputeCategoricalCrossEntropy(CategoricalCrossEntropyVectorComputeTestCase testCase) {
        CategoricalCrossEntropy CategoricalCrossEntropy = new CategoricalCrossEntropy();

        Vector computeExpectedVector = Vector.of(testCase.computeExpected());
        Vector computeActualVector = Vector.of(testCase.computeActual());

        double actual = CategoricalCrossEntropy.compute(computeExpectedVector, computeActualVector);

        Assertions.assertEquals(testCase.expected(), actual, TOLERANCE);
    }

    static Stream<CategoricalCrossEntropyVectorComputeTestCase> provideCategoricalCrossEntropyComputeTestCase()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = CategoricalCrossEntropyVectorComputeTestCase.class
                .getResourceAsStream("/tests/math/function/loss/cce-vector-compute.json")) {
            List<CategoricalCrossEntropyVectorComputeTestCase> cases = mapper.readValue(is, new TypeReference<>() {
            });
            return cases.stream();
        }
    }
}
