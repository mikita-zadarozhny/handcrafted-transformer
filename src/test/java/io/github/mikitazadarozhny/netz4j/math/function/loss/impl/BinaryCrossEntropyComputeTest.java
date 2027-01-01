package io.github.mikitazadarozhny.netz4j.math.function.loss.impl;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.util.List;
import java.util.stream.Stream;

class BinaryCrossEntropyComputeTest {

    private static final double TOLERANCE = 0.0001;

    record BinaryCrossEntropyComputeTestCase(String name, double computeExpected,
                                             double computeActual, double expected) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{index}: {0}")
    @MethodSource("provideBinaryCrossEntropyComputeTestCase")
    void shouldComputeBinaryCrossEntropy(BinaryCrossEntropyComputeTestCase testCase) {
        BinaryCrossEntropy binaryCrossEntropy = new BinaryCrossEntropy();

        double actual = binaryCrossEntropy.compute(testCase.computeExpected(), testCase.computeActual());

        Assertions.assertEquals(testCase.expected(), actual, TOLERANCE);
    }

    static Stream<BinaryCrossEntropyComputeTestCase> provideBinaryCrossEntropyComputeTestCase()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = BinaryCrossEntropyComputeTestCase.class
                .getResourceAsStream("/tests/math/function/loss/bce-compute.json")) {
            List<BinaryCrossEntropyComputeTestCase> cases = mapper.readValue(is, new TypeReference<>() {
            });
            return cases.stream();
        }
    }
}
