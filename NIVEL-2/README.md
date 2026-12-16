# 🧠 Desmistificando-IA — Nível 2: MLP 2-2-1 e o Desafio do XOR

![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)
![Nível](https://img.shields.io/badge/N%C3%ADvel-2%20(MLP)-blue)
![Hardware](https://img.shields.io/badge/Hardware-PIC16F876A-orange)
![Clock](https://img.shields.io/badge/Clock-20MHz-yellow)
![Baud](https://img.shields.io/badge/Serial-115200%20bps-lightgrey)

## 📖 Sobre este Nível

No **Nível 1**, provei que um único neurônio (Perceptron) consegue aprender classificações linearmente separáveis. Mas existe um limite matemático clássico: **um único neurônio não consegue resolver o problema XOR** (ou qualquer função não linearmente separável).

Neste **Nível 2**, adicionei uma **camada oculta (MLP 2-2-1)** e implementei o algoritmo de **Backpropagation (Regra Delta Generalizada)** rodando em um microcontrolador **PIC16F876A de 8 bits**.

> **O Desafio:** Fazer a rede aprender a porta lógica XOR — `(0,0)->0`, `(1,0)->1`, `(0,1)->1`, `(1,1)->0` — e persistir o conhecimento na EEPROM para sobreviver ao reset.

---

## 🧠 Arquitetura da Rede (MLP 2-2-1)

```text
      X (RB1) ──┐
                 ├── [ NO1 ] ──┐
      Y (RB2) ──┐              ├── [ NS ] ──> Saída Real (RB0)
                 ├── [ NO2 ] ──┘
       Bias ────┘
