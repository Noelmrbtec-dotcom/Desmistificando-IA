# 🧠 Desmistificando-IA — Nível 3: Ponto Fixo (Q4.12), ReLU e o Limite do Hardware

![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)
![Nível](https://img.shields.io/badge/N%C3%ADvel-3%20(Ponto%20Fixo)-blue)
![Formato](https://img.shields.io/badge/Formato-Q4.12%20(signed%20int16)-orange)
![Ativação](https://img.shields.io/badge/Ativa%C3%A7%C3%A3o-ReLU%20%2B%20Linear-yellow)
![Hardware](https://img.shields.io/badge/Hardware-PIC16F876A-red)

## 📖 Sobre este Nível

No **Nível 2**, a rede MLP 2-2-1 aprendeu o problema XOR usando `float` e função Sigmoid. Funcionou, mas escancarou o gargalo de um microcontrolador de 8 bits sem FPU: a biblioteca de ponto flutuante em software, o `exp()` e a conversão `%f` na serial deixaram o treinamento lento e pesado.

Neste **Nível 3**, reescrevi toda a rede em **ponto fixo Q4.12 (`signed int16`)**, troquei a Sigmoid por **ReLU na camada oculta + saída linear** e removi completamente qualquer dependência de ponto flutuante.

> **Objetivo:** Provar que é possível treinar e inferir uma rede neural diretamente no hardware, sem GPU, sem FPU e sem biblioteca `float` — usando apenas o multiplicador inteiro. 

---

## 🔢 Formato Q4.12

Representação em `signed int16` com 1 bit de sinal, 3 bits inteiros e 12 bits fracionários:

| Propriedade | Valor |
| :--- | :--- |
| Tipo | `signed int16` |
| Faixa | −8.0 a +7.9998 |
| Resolução | `1/4096 ≈ 0.000244` |
| `1.0` em Q4.12 | `4096` |
| `0.5` em Q4.12 | `2048` |

### Multiplicação com Arredondamento Simétrico
```c
#define QMUL(a,b) ((signed int16)((((signed int32)(a) * (signed int32)(b)) + 2048) >> 12))

## ⚡ Benchmark de Treinamento

Nas mesmas condições de hardware e simulação (PIC16F876A a **20 MHz**, Serial **115200 bps**):

| Métrica | Nível 2 (Float + Sigmoid) | Nível 3 (Q4.12 + ReLU) |
| :--- | :--- | :--- |
| Tempo relativo de treino | 100% | **~2% (98% mais rápido)** |
| Speedup aproximado | 1× | **~50×** |
| Biblioteca `float` | Sim | **Não** |
| `exp()` | Sim | **Não (ReLU + linear)** |
| `fprintf("%f")` | Sim | **Não (inteiro escalado)** |

> **Observação técnica:** o ganho de ~98% no tempo decorre da soma de três fatores: eliminação da aritmética `float` em software, remoção do `exp()` (Sigmoid) com adoção de ReLU/linear e redução drástica de épocas até a convergência com a inicialização quebrada para XOR.
