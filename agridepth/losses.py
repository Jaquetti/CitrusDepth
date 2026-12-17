#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Losses do AgriDepth — todas em log-space, compartilhadas entre Etapa 1 e Etapa 2.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F


def safe_log_depth(depth_m: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return torch.log(torch.clamp(depth_m, min=eps))


def make_half_res(t: torch.Tensor) -> torch.Tensor:
    return F.interpolate(t, scale_factor=0.5, mode="bilinear", align_corners=False)


def teacher_valid_mask(teacher_depth: torch.Tensor,
                       min_depth: float = 0.3,
                       max_depth: float = 80.0,
                       sky_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Pixels do teacher que valem como supervisão.

    O limite SUPERIOR importa: o DA3 métrico não emite NaN no céu, emite um valor
    grande e finito. Sem o clamp, o céu visto através da copa era supervisionado a
    peso total como se fosse geometria real — e depois excluído da avaliação, que
    já filtrava por max_depth. Treinava-se numa coisa que nunca era medida.

    `sky_mask` (1 = céu) existe porque o limiar sozinho NÃO resolve isso neste
    domínio. Medido no cache DA3 completo (20.562 frames) e nas máscaras de céu
    (300 frames amostrados, 480x640):

        o céu é 25,0% dos pixels, com mediana de 31,8 m (p05 17,6 / p95 55,2)
        `max_depth=80` captura     1,45% dos pixels de céu
        `max_depth=66` capturaria  3,28% dos pixels de céu

    Ou seja: o clamp existe e dispara (470 dos 20.562 frames chegam a passar de
    80 m; o máximo global é 106 m), mas pega só a franja mais alta. ~98,5% do céu
    passa pelo limiar e era supervisionado a peso total — como um platô de valor
    constante (desvio-padrão 0.00 em alguns frames) que o LiDAR nunca mede.

    Baixar o `max_depth` para morder o platô não serve: sua mediana (31,8 m) fica
    DENTRO da faixa de cena real (fim da rua de plantio a 40 m+), então um limiar
    que pegasse o céu cortaria geometria verdadeira junto. A máscara separa as duas
    coisas por semântica, não por valor.

    Efeito colateral aceito: a silhueta copa-contra-céu deixa de contribuir para o
    `grad`. É a decisão certa — a descontinuidade que o teacher ensina ali é falsa
    (7.8 m -> 57.2 m, quando a verdade é 7.8 m -> infinito).
    """
    valid = (torch.isfinite(teacher_depth)
             & (teacher_depth > min_depth)
             & (teacher_depth < max_depth))
    if sky_mask is not None:
        valid = valid & (sky_mask <= 0.5)
    return valid.float()


# ══════════════════════════════════════════════════════════
# Supervisão densa (teacher)
# ══════════════════════════════════════════════════════════
def masked_log_l1(log_pred: torch.Tensor, log_tgt: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(log_pred * mask, log_tgt * mask, reduction="sum") / mask.sum().clamp_min(1.0)


def multiscale_log_l1(log_pred: torch.Tensor, log_tgt: torch.Tensor,
                      mask: torch.Tensor, w_full: float = 1.0) -> torch.Tensor:
    """
    `w_full` * full-res + (1 - `w_full`) * half-res.

    O DEFAULT MUDOU DE 0.7 PARA 1.0, ou seja, o termo de meia resolucao esta
    desligado por padrao. A divisao foi ablacionada em 1.0, 0.7 e 0.5, com tudo
    o mais identico inclusive a semente (`analysis/abl_logl1_multiescala.sh`).
    As tres variantes ficaram dentro de 0,14% umas das outras no desvio-padrao
    do erro em log, contra um piso de 0,76% nessa metrica, e a de 1.0 saiu 1,58%
    melhor em AbsRel que a de 0.7 e 0,22% melhor que a de 0.5, contra um piso de
    0,29% em AbsRel. O piso e o espalhamento de tres replicas do braco 1.0 que
    diferem so na semente, no MESMO protocolo dos bracos (mobilenetv3_large_100,
    15 epocas); o piso de 2,69% da Etapa 1 e do mobilenetv4_conv_medium a 50
    epocas em val_loss e NAO se aplica aqui. Resultados em `runs/abl_logl1.json`,
    piso em `runs/piso_abl15.json`.

    ATENCAO PARA REPRODUCAO: os checkpoints reportados (`runs/stage1_mnv3l`,
    `runs/stage2_mnv3l` e tudo que deriva deles) foram treinados com 0.7 e NAO
    sao reproduzidos por este default. Para reproduzi-los, passe
    `--logl1_w_full 0.7`.

    O limiar da máscara reduzida é 0.99, não 0.5. Reduzir a máscara por
    interpolação bilinear dá valores intermediários na borda do que foi excluído;
    com 0.5 esses pixels entravam, e o ALVO deles já é uma mistura bilinear que
    contém a profundidade excluída. Com a máscara de céu ligada isso reintroduzia
    o céu por 147 de 245.760 pixels half-res. `multiscale_gradient_loss_log` já
    usava 0.99 pelo mesmo motivo — o 0.5 aqui era inconsistência, não escolha.
    """
    full = masked_log_l1(log_pred, log_tgt, mask)
    half = masked_log_l1(make_half_res(log_pred), make_half_res(log_tgt),
                         (make_half_res(mask) > 0.99).float())
    return w_full * full + (1.0 - w_full) * half


def silog_loss_from_log(log_pred: torch.Tensor, log_tgt: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
    """
    Desvio-padrão do erro em log-space — penaliza estrutura, ignora escala global.

    NÃO tem mais o fator x10 embutido. Ele fazia `w_silog=0.35` significar um peso
    efetivo de 3.5, então o SILog dominava o logL1 em ~4x apesar da tabela de
    hiperparâmetros sugerir o contrário. O fator foi movido para o peso default
    (`w_silog=3.5`): a loss resultante é numericamente idêntica (a diferença
    fica abaixo de 1 ULP do float32), mas o número reportado agora é o peso real.
    """
    d = (log_pred - log_tgt) * mask
    n = mask.sum().clamp_min(1.0)
    mean = d.sum() / n
    var = (d * d).sum() / n - mean * mean
    # O eps é do GRADIENTE, não do forward: sqrt(0) é 0, mas d/dx sqrt(x) = 1/(2√x)
    # explode e o backward vira NaN. Basta um frame cujo erro mascarado seja
    # constante — improvável, mas a margem encolheu quando a máscara de céu passou
    # a remover ~25% dos pixels.
    return torch.sqrt(torch.clamp(var, min=0.0) + 1e-12)


def gradient_loss_log(log_pred: torch.Tensor, log_tgt: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
    px = log_pred[:, :, :, 1:] - log_pred[:, :, :, :-1]
    py = log_pred[:, :, 1:, :] - log_pred[:, :, :-1, :]
    tx = log_tgt[:, :, :, 1:] - log_tgt[:, :, :, :-1]
    ty = log_tgt[:, :, 1:, :] - log_tgt[:, :, :-1, :]

    mx = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    my = mask[:, :, 1:, :] * mask[:, :, :-1, :]

    loss = (F.l1_loss(px * mx, tx * mx, reduction="sum")
            + F.l1_loss(py * my, ty * my, reduction="sum"))
    denom = mx.sum().clamp_min(1.0) + my.sum().clamp_min(1.0)
    return loss / denom


def multiscale_gradient_loss_log(log_pred: torch.Tensor, log_tgt: torch.Tensor,
                                 mask: torch.Tensor, scales: int = 4) -> torch.Tensor:
    """
    Gradient matching em `scales` níveis de resolução (MegaDepth / MiDaS).

    A versão de uma escala só usa diferença finita de 1 pixel e portanto só
    enxerga a frequência mais alta. Descontinuidades que importam aqui — tronco
    contra fundo, linha de plantio contra céu — se estendem por dezenas de pixels
    e são praticamente invisíveis nessa escala. Reduzir a resolução a cada nível
    traz essas transições de média frequência para dentro da janela de 1 pixel.
    """
    total = log_pred.new_zeros(())
    p, t, m = log_pred, log_tgt, mask
    used = 0
    for i in range(max(1, scales)):
        if min(p.shape[-2:]) < 4 or m.sum() < 1:
            break
        total = total + gradient_loss_log(p, t, m)
        used += 1
        if i < scales - 1:
            p, t = make_half_res(p), make_half_res(t)
            # >0.99: só mantém regiões inteiramente válidas após o downsample,
            # senão pixels da borda da máscara entram com validade parcial.
            m = (make_half_res(m) > 0.99).float()
    return total / max(1, used)


def sky_floor_loss(log_pred: torch.Tensor, sky_mask: torch.Tensor,
                   floor_m: float = 30.0) -> torch.Tensor:
    """
    Piso unilateral de profundidade no céu. Penaliza SÓ quando o céu é previsto
    mais perto que `floor_m`; gradiente exatamente zero depois disso.

    Existe porque `--sky_mask_dir` remove o céu da supervisão — e supervisão era a
    única coisa que determinava o valor ali. Sem gradiente, a região fica livre e
    a rede a preenche com o que o contexto convolucional produzir. Medido no run
    `stage1_mnv4_sky` (época 21): o céu colapsou para 3,12 m (p05 2,92 / p95 3,52),
    contra 9,74 m da cena real — ou seja, TRÊS VEZES MAIS PERTO que a cena, quando
    a verdade é infinito.

    Isso não aparece em métrica nenhuma (o LiDAR não retorna céu, então a avaliação
    ignora a região), mas destrói o mapa como produto: um quarto superior de cada
    frame lendo 3 m é uma parede fantasma à frente do robô. É pior que o defeito
    que a máscara veio corrigir — o platô do teacher errava para LONGE, o que falha
    de forma segura; isto erra para PERTO.

    A dobradiça é unilateral de propósito. A verdade sobre o céu é `d = ∞`; um alvo
    constante (`céu = 80 m`) seria mentira, ainda que inofensiva. Afirmar apenas
    `d >= floor_m` é verdade, e por zerar depois de satisfeita a loss preserva a
    economia de capacidade que motivou a máscara (o céu consumia 33,5% do
    numerador do logL1). Por isso o peso quase não importa: 0.1 basta.

    `floor_m` deve ficar acima da cena real mas dentro do domínio do teacher —
    30 m é confortável aqui, onde o p95 do teacher fora do céu é 8,0 m.
    """
    if sky_mask is None:
        return log_pred.new_zeros(())
    floor_log = math.log(max(floor_m, 1e-6))
    viol = (floor_log - log_pred).clamp_min(0.0) * sky_mask
    return viol.sum() / sky_mask.sum().clamp_min(1.0)


def edge_aware_smoothness_log(log_depth: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    def gx(t): return t[:, :, :, 1:] - t[:, :, :, :-1]
    def gy(t): return t[:, :, 1:, :] - t[:, :, :-1, :]

    dx = gx(log_depth).abs()
    dy = gy(log_depth).abs()

    gray = 0.2989 * img[:, 0:1] + 0.5870 * img[:, 1:2] + 0.1140 * img[:, 2:3]
    wx = torch.exp(-10.0 * gx(gray).abs())
    wy = torch.exp(-10.0 * gy(gray).abs())

    return (dx * wx).mean() + (dy * wy).mean()


# ══════════════════════════════════════════════════════════
# Supervisão esparsa (LiDAR)
# ══════════════════════════════════════════════════════════
# Densidade dos pontos de LiDAR por faixa de profundidade, medida neste dataset
# (200 frames, ~7.700 pontos válidos por frame). 73% dos pontos ficam abaixo de
# 6 m — consequência da geometria do sensor e de o pomar ser cena de campo
# próximo, não de um defeito.
LIDAR_BAND_DENSITY = ((0.3, 2.0, 0.243), (2.0, 4.0, 0.344), (4.0, 6.0, 0.143),
                      (6.0, 10.0, 0.147), (10.0, 20.0, 0.073), (20.0, 80.0, 0.050))


def lidar_band_weights(lidar_depth: torch.Tensor, balance: float = 1.0) -> torch.Tensor:
    """
    Peso por ponto, inversamente proporcional à densidade da sua faixa.

    A `lidar_anchor_loss` é uma média sobre os pontos válidos. Como 73% deles
    estão abaixo de 6 m, o campo próximo domina o gradiente por ~10x e o modelo
    otimiza onde já acerta. Medido: o viés vai de 1,17x (prevê longe demais a
    0,3-2 m) para 0,49x (prevê perto demais acima de 20 m) — compressão da faixa
    dinâmica, herdada do teacher, que os pontos distantes teriam informação para
    corrigir mas não têm peso para isso.

    `balance=0` reproduz o comportamento antigo (peso uniforme); `balance=1`
    equaliza as faixas. Valores intermediários interpolam — o campo distante é
    também o mais ruidoso na projeção do LiDAR, então equalizar por completo
    pode não ser o ótimo.
    """
    w = torch.ones_like(lidar_depth)
    if balance <= 0.0:
        return w
    dens = torch.tensor([d for _, _, d in LIDAR_BAND_DENSITY], device=lidar_depth.device)
    ref = dens.mean()
    for (lo, hi, d) in LIDAR_BAND_DENSITY:
        band = (lidar_depth >= lo) & (lidar_depth < hi)
        w = torch.where(band, (ref / d) ** balance, w)
    return w


def lidar_anchor_loss(log_pred: torch.Tensor, lidar_depth: torch.Tensor,
                      lidar_mask: torch.Tensor, delta: float = 0.5,
                      balance: float = 0.0) -> torch.Tensor:
    """
    Huber em log-space nos pixels válidos — robusto a outliers do LiDAR.

    `balance > 0` pondera os pontos pela densidade da faixa de profundidade
    (ver `lidar_band_weights`). A normalização usa a soma dos PESOS, não a
    contagem de pontos, para que a escala da loss não mude com o balanceamento.
    """
    log_lidar = safe_log_depth(lidar_depth)
    mask_f = lidar_mask.float() * lidar_band_weights(lidar_depth, balance)
    n = mask_f.sum().clamp_min(1.0)
    diff = (log_pred - log_lidar) * (lidar_mask.float())
    abs_diff = diff.abs()
    huber = torch.where(abs_diff <= delta,
                        0.5 * diff * diff,
                        delta * (abs_diff - 0.5 * delta))
    return (huber * mask_f).sum() / n


def lidar_gradient_loss(log_pred: torch.Tensor, lidar_depth: torch.Tensor,
                        lidar_mask: torch.Tensor) -> torch.Tensor:
    """
    Normaliza pelo denominador COMBINADO (x+y), igual a `gradient_loss_log`.

    Antes somava duas médias separadas, o que dava a esta loss ~2x a escala da
    equivalente densa: `--w_lidar_grad 0.35` valia o dobro de `--w_grad 0.35`.
    Está desligada por default, então isso nunca mordeu — mas era uma armadilha
    para quem fosse ligá-la assumindo pesos comparáveis.
    """
    log_lidar = safe_log_depth(lidar_depth)
    mask_f = lidar_mask.float()

    px = log_pred[:, :, :, 1:] - log_pred[:, :, :, :-1]
    py = log_pred[:, :, 1:, :] - log_pred[:, :, :-1, :]
    lx = log_lidar[:, :, :, 1:] - log_lidar[:, :, :, :-1]
    ly = log_lidar[:, :, 1:, :] - log_lidar[:, :, :-1, :]

    mx = mask_f[:, :, :, 1:] * mask_f[:, :, :, :-1]
    my = mask_f[:, :, 1:, :] * mask_f[:, :, :-1, :]

    loss = ((px - lx).abs() * mx).sum() + ((py - ly).abs() * my).sum()
    return loss / (mx.sum() + my.sum()).clamp_min(1.0)


def lidar_scale_loss(log_pred: torch.Tensor, lidar_depth: torch.Tensor,
                     lidar_mask: torch.Tensor, min_valid: int = 50) -> torch.Tensor:
    """
    Penaliza o bias global de escala por amostra, em log-space.

    Usa MÉDIA, não mediana: a mediana propaga gradiente para um único pixel por
    amostra (sinal quase nulo, e ainda exigia loop Python). A média em log-space
    é exatamente o shift ótimo em L2 e é diferenciável em todos os pixels válidos.
    """
    log_lidar = safe_log_depth(lidar_depth)
    m = lidar_mask.float()

    n = m.sum(dim=(1, 2, 3))                                     # [B]
    valid = (n >= min_valid).float()
    denom = n.clamp_min(1.0)

    pred_mean = (log_pred * m).sum(dim=(1, 2, 3)) / denom
    lidar_mean = (log_lidar * m).sum(dim=(1, 2, 3)) / denom

    diff = (pred_mean - lidar_mean).abs() * valid
    return diff.sum() / valid.sum().clamp_min(1.0)


# ══════════════════════════════════════════════════════════
# Composição
# ══════════════════════════════════════════════════════════
def compute_losses(log_pred: torch.Tensor,
                   rgb: torch.Tensor,
                   log_teacher: torch.Tensor,
                   teacher_mask: torch.Tensor,
                   weights: dict,
                   log_pred_aug: Optional[torch.Tensor] = None,
                   lidar_depth: Optional[torch.Tensor] = None,
                   lidar_mask: Optional[torch.Tensor] = None,
                   sky_mask: Optional[torch.Tensor] = None,
                   grad_scales: int = 4,
                   sky_floor_m: float = 30.0,
                   lidar_balance: float = 0.0,
                   logl1_w_full: float = 1.0):
    """
    Retorna (loss_total, dict de termos individuais como tensores escalares).

    Termos com peso 0 não são calculados — evita trabalho puro desperdiçado.
    """
    zero = log_pred.new_zeros(())
    terms = {}

    terms["logL1"] = (multiscale_log_l1(log_pred, log_teacher, teacher_mask,
                                        w_full=logl1_w_full)
                      if weights.get("log_l1", 0.0) != 0.0 else zero)
    terms["silog"] = (silog_loss_from_log(log_pred, log_teacher, teacher_mask)
                      if weights.get("silog", 0.0) != 0.0 else zero)
    terms["grad"] = (multiscale_gradient_loss_log(log_pred, log_teacher,
                                                  teacher_mask, scales=grad_scales)
                     if weights.get("grad", 0.0) != 0.0 else zero)
    terms["smooth"] = (edge_aware_smoothness_log(log_pred, rgb)
                       if weights.get("smooth", 0.0) != 0.0 else zero)
    terms["cons"] = (F.l1_loss(log_pred, log_pred_aug.detach())
                     if (weights.get("cons", 0.0) != 0.0 and log_pred_aug is not None) else zero)

    # Só faz sentido com a máscara de céu ligada: é ela que cria a região sem
    # supervisão que este termo impede de colapsar.
    has_sky = sky_mask is not None and weights.get("sky_floor", 0.0) != 0.0
    terms["sky_floor"] = (sky_floor_loss(log_pred, sky_mask, sky_floor_m)
                          if has_sky else zero)

    has_lidar = lidar_depth is not None and lidar_mask is not None
    terms["lidar"] = (lidar_anchor_loss(log_pred, lidar_depth, lidar_mask,
                                        balance=lidar_balance)
                      if (has_lidar and weights.get("lidar", 0.0) != 0.0) else zero)
    terms["lidar_grad"] = (lidar_gradient_loss(log_pred, lidar_depth, lidar_mask)
                           if (has_lidar and weights.get("lidar_grad", 0.0) != 0.0) else zero)
    terms["lidar_scale"] = (lidar_scale_loss(log_pred, lidar_depth, lidar_mask)
                            if (has_lidar and weights.get("lidar_scale", 0.0) != 0.0) else zero)

    key_of = {
        "logL1": "log_l1", "silog": "silog", "grad": "grad", "smooth": "smooth",
        "cons": "cons", "sky_floor": "sky_floor", "lidar": "lidar",
        "lidar_grad": "lidar_grad", "lidar_scale": "lidar_scale",
    }
    total = zero
    for name, t in terms.items():
        total = total + weights.get(key_of[name], 0.0) * t

    return total, terms
