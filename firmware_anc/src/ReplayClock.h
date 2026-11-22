#pragma once

#include <Arduino.h>
#include <stm32h7xx_hal.h>

// Call after HAL_SAI_Init and before enabling SPI2. i2sDivider is 2*I2SDIV+ODD.
static inline bool matchReplayClock(uint32_t &kernelHz, uint32_t &i2sDivider, float &sampleRateHz) {
    const uint32_t cr1 = SAI2_Block_A->CR1;
    if ((cr1 & (SAI_xCR1_MODE | SAI_xCR1_SYNCEN | SAI_xCR1_NODIV)) != SAI_MODEMASTER_RX) {
        return false;
    }

    // H747 RM0399, SAI clock generator (NODIV=0): fs = kernel / (MCKDIV * 256 * (OSR+1)).
    // On this six-bit H7 SAI, MCKDIV=0 and MCKDIV=1 both divide by one.
    const uint32_t mckdiv = (cr1 & SAI_xCR1_MCKDIV) >> SAI_xCR1_MCKDIV_Pos;
    const uint32_t frameDivider = (mckdiv ? mckdiv : 1U) * ((cr1 & SAI_xCR1_OSR) ? 512U : 256U);
    const uint32_t spiDivider = frameDivider / 64U;  // stereo I2S, two 32-bit slots
    if (spiDivider > 511U) {
        return false;
    }

    // The H747 SAI23 and SPI123 muxes encode PLL1Q, PLL2P, PLL3P, I2S_CKIN, PER_CK
    // in the same order. An external I2S_CKIN's actual rate is unknown to this board.
    const uint32_t saiSource = __HAL_RCC_GET_SAI23_SOURCE();
    if (saiSource == RCC_SAI23CLKSOURCE_PIN || saiSource > RCC_SAI23CLKSOURCE_CLKP) {
        return false;
    }
    const uint32_t hz = HAL_RCCEx_GetPeriphCLKFreq(RCC_PERIPHCLK_SAI23);
    if (hz == 0) {
        return false;
    }
    const uint32_t mux = saiSource >> RCC_D2CCIP1R_SAI23SEL_Pos;
    __HAL_RCC_SPI123_CONFIG(mux << RCC_D2CCIP1R_SPI123SEL_Pos);
    if (HAL_RCCEx_GetPeriphCLKFreq(RCC_PERIPHCLK_SPI123) != hz) {
        return false;
    }

    kernelHz = hz;
    i2sDivider = spiDivider;
    sampleRateHz = static_cast<float>(hz) / static_cast<float>(frameDivider);
    return true;
}
