"""Desenha as previsões do comando detect sobre a imagem original."""

import argparse
import csv
import xml.etree.ElementTree as ET
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CORES = {
    "Missing_hole": "#32e89d",
    "Mouse_bite": "#ffb44c",
    "Open_circuit": "#5bd9ff",
    "Short": "#ff606c",
    "Spur": "#c39aff",
    "Spurious_copper": "#f8eb54",
}


def desenhar(imagem, deteccoes, titulo):
    desenho = ImageDraw.Draw(imagem)
    espessura = max(2, round(imagem.width / 700))
    tamanho = max(14, round(imagem.width / 120))
    try:
        fonte = ImageFont.truetype("DejaVuSans.ttf", tamanho)
    except OSError:
        fonte = ImageFont.load_default()

    desenho.text((12, 10), titulo, font=fonte, fill="white", stroke_width=2, stroke_fill="black")

    for deteccao in deteccoes:
        classe = deteccao["classe"]
        confianca = deteccao.get("confianca")
        cor = CORES.get(classe, "white")

        # O CSV usa limites finais exclusivos. O retângulo do Pillow é inclusivo.
        x0 = max(0, floor(float(deteccao["xmin"])))
        y0 = max(0, floor(float(deteccao["ymin"])))
        x1 = min(imagem.width - 1, ceil(float(deteccao["xmax"])) - 1)
        y1 = min(imagem.height - 1, ceil(float(deteccao["ymax"])) - 1)
        if x1 < x0 or y1 < y0:
            continue
        desenho.rectangle((x0, y0, x1, y1), outline=cor, width=espessura)

        rotulo = classe if confianca is None else f"{classe} {float(confianca):.1%}"
        esquerda, topo, direita, base = desenho.textbbox((0, 0), rotulo, font=fonte)
        largura = direita - esquerda + 8
        altura = base - topo + 6
        x = min(x0, max(0, imagem.width - largura))
        y = y0 - altura if y0 >= altura else min(y1 + 1, max(0, imagem.height - altura))
        desenho.rectangle((x, y, x + largura - 1, y + altura - 1), fill=cor)
        desenho.text((x + 4 - esquerda, y + 3 - topo), rotulo, font=fonte, fill="black")


def ler_ground_truth(caminho_xml):
    raiz = ET.parse(caminho_xml).getroot()
    caixas = []
    for objeto in raiz.findall("object"):
        caixa = objeto.find("bndbox")
        if caixa is None:
            continue
        # XML Pascal VOC usa xmin/ymin em base 1 e borda maxima inclusiva.
        caixas.append({
            "classe": objeto.findtext("name", "classe_desconhecida"),
            "xmin": float(caixa.findtext("xmin")) - 1,
            "ymin": float(caixa.findtext("ymin")) - 1,
            "xmax": float(caixa.findtext("xmax")),
            "ymax": float(caixa.findtext("ymax")),
        })
    return caixas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagem", type=Path, help="A mesma imagem passada ao comando detect")
    parser.add_argument("csv", type=Path, help="CSV gerado pelo detector")
    parser.add_argument("saida", type=Path, help="Imagem anotada, por exemplo defeitos.png")
    parser.add_argument("--ground-truth", type=Path,
                        help="XML VOC da imagem. Salva painel Ground truth | Predicoes.")
    args = parser.parse_args()
    entradas = [args.imagem.resolve(), args.csv.resolve()]
    if args.ground_truth:
        entradas.append(args.ground_truth.resolve())
    if args.saida.resolve() in entradas:
        parser.error("Escolha um arquivo de saída diferente das entradas.")

    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as arquivo:
            leitor = csv.DictReader(arquivo)
            colunas = {"classe", "confianca", "xmin", "ymin", "xmax", "ymax"}
            if not colunas.issubset(leitor.fieldnames or []):
                raise ValueError("O CSV precisa ter o cabeçalho do comando detect.")
            deteccoes = list(leitor)
        with Image.open(args.imagem) as original:
            imagem = original.convert("RGB")
        if args.ground_truth:
            ground_truth = ler_ground_truth(args.ground_truth)
            painel_gt = imagem.copy()
            painel_pred = imagem.copy()
            desenhar(painel_gt, ground_truth, "Ground truth")
            desenhar(painel_pred, deteccoes, "Predicoes")
            painel = Image.new("RGB", (imagem.width * 2, imagem.height))
            painel.paste(painel_gt, (0, 0))
            painel.paste(painel_pred, (imagem.width, 0))
            painel.save(args.saida)
        else:
            desenhar(imagem, deteccoes, "Predicoes")
            imagem.save(args.saida)
    except (OSError, TypeError, ValueError, OverflowError) as erro:
        parser.exit(1, f"Erro: {erro}\n")

    print(f"{len(deteccoes)} previsões no CSV. Imagem salva em {args.saida}")


if __name__ == "__main__":
    main()
