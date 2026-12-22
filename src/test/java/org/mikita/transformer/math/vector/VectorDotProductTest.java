package org.mikita.transformer.math.vector;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.math.BigDecimal;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class VectorDotProductTest {

    @Nested
    class ValidCases {

        record ValidVectorDotProductTestCase(String name, BigDecimal[] first,
                                             BigDecimal[] second, BigDecimal expected) {
            @Override
            public String toString() {
                return name;
            }
        }

        @ParameterizedTest(name = "{index}: {0}")
        @MethodSource("provideValidVectorDotProductTestCases")
        void shouldDotProduct_whenVectorsAreCompatible(ValidVectorDotProductTestCase testCase) {

            // given
            Vector firstVector = Vector.of(testCase.first());
            Vector secondVector = Vector.of(testCase.second());

            // when
            BigDecimal actualDotProduct = firstVector.dotProduct(secondVector);

            // then
            assertEquals(testCase.expected, actualDotProduct);
        }

        static Stream<ValidVectorDotProductTestCase> provideValidVectorDotProductTestCases()
                throws Exception {

            ObjectMapper mapper = new ObjectMapper();
            try (InputStream is = ValidVectorDotProductTestCase.class
                    .getResourceAsStream("/tests/math/vector/vector-dot-product-valid.json")) {
                List<ValidVectorDotProductTestCase> cases = mapper.readValue(is, new TypeReference<>() {
                });
                return cases.stream();
            }
        }
    }

    @Nested
    class InvalidCases {

        record InvalidVectorDotProductTestCase(String name, BigDecimal[] first, BigDecimal[] second,
                                               String expectedException, String expectedExceptionMessage) {
            @Override
            public String toString() {
                return name;
            }

            @SuppressWarnings("unchecked")
            public Class<? extends Exception> exceptionClass() {
                try {
                    return (Class<? extends Exception>) Class.forName(expectedException);
                } catch (ClassNotFoundException e) {
                    throw new RuntimeException(e);
                }
            }
        }

        @ParameterizedTest(name = "{index}: {0}")
        @MethodSource("provideInvalidVectorDotProductTestCases")
        void shouldThrow_whenVectorsAreIncompatible(InvalidVectorDotProductTestCase testCase) {

            // given
            Vector firstVector = Vector.of(testCase.first());
            Vector secondVector = Vector.of(testCase.second());

            // when
            Exception actualException = assertThrows(testCase.exceptionClass(), () -> firstVector.dotProduct(secondVector));

            // then
            assertEquals(testCase.expectedExceptionMessage, actualException.getMessage());
        }

        static Stream<InvalidVectorDotProductTestCase> provideInvalidVectorDotProductTestCases()
                throws Exception {

            ObjectMapper mapper = new ObjectMapper();
            try (InputStream is = InvalidVectorDotProductTestCase.class
                    .getResourceAsStream("/tests/math/vector/vector-dot-product-invalid.json")) {
                List<InvalidVectorDotProductTestCase> cases = mapper.readValue(is, new TypeReference<>() {
                });
                return cases.stream();
            }
        }
    }
}
