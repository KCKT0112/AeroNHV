from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import struct
import numpy as np
import torch

MAGIC = b"NHVM\x01\x00\x00\x00"

# Embedded 256-entry BLIT/LF lookup table from NHV physical glottal model
_LF_KEYS_B64 = (
    "CtcjPIgAKDwXRSw8Z6UwPC0iNTwivDk8A3Q+PJNKQzyaQEg85FZNPESOUjyP51c8pGNdPGMDYzy2x2g8irFuPNLBdDyJ+Xo8"
    "2KyAPKbxgzy2S4c8k7uKPMlBjjzr3pE8jZOVPElgmTy6RZ08gkShPEVdpTytkKk8Zt+tPCJKsjyY0bY8g3a7PKE5wDy3G8U8"
    "jx3KPPc/zzzDg9Q8zOnZPPBy3zwVIOU8JPLqPA3q8DzGCPc8TU/9PFHfAT3pKwU99Y0IPQEGDD2clA89WToTPc/3Fj2XzRo9"
    "ULwePZzEIj0h5yY9iiQrPYZ9Lz3H8jM9B4U4PQE1PT13A0I9LvFGPfP+Sz2WLVE97H1WPdHwWz0lh2E9zkFnPbohbT3aJ3M9"
    "J1V5PaCqfz2lFIM9GGmGPTPTiT2CU409luqQPQOZlD1hX5g9TD6cPWM2oD1JSKQ9p3SoPSq8rD2AH7E9YJ+1PYM8uj2n9749"
    "j9HDPQTLyD3S5M09zR/TPct82D2q/N09TaDjPZxo6T2FVu89/2r1PQKn+z3IBQE+2UwEPjqpBz53Gws+HaQOPr5DEj7w+hU+"
    "TMoZPm+yHT75syE+ks8lPuAFKj6UVy4+XsUyPvVPNz4V+Ds+fr5APvSjRT5CqUo+N89PPqYWVT5rgFo+Yw1gPnS+ZT6JlGs+"
    "kpBxPoazdz5j/n0+FjmCPvWHhT5Y7Ig+yWaMPtr3jz4doJM+KGCXPpc4mz4IKp8+HTWjPn5apz7Vmqs+0vavPilvtD6RBLk+"
    "yLe9PpGJwj6wesc+9IvMPiu+0T4tEtc+1ojcPgcj4j6m4ec+osXtPuzP8z5+Afo+rC0APz9vAz//xQY/djIKPzG1DT/AThE/"
    "uf8UP7PIGD9Kqhw/H6UgP9a5JD8X6Sg/jjMtP+2ZMT/pHDY/Pb06P6Z7Pz/pWEQ/zlVJPyNzTj+6sVM/bhJZPxqWXj+iPWQ/"
    "8AlqP/P7bz+gFHY/81R8P/ZegT9LqIQ//waIP557iz+1Bo8/16iSP5tilj+ZNJo/bh+eP74joj8tQqY/ZXuqPxXQrj/vQLM/"
    "qs63PwJ6vD+3Q8E/kCzGP1Y1yz/aXtA/8KnVP3IX2z9AqOA/QF3mP1437D+KN/I/vF74P/Kt/j8YkwJAQeQFQPxKCUDVxwxA"
    "XVsQQCcGFEDKyBdA4aMbQAuYH0DspSNAK84nQHIRLEBycDBA4Os0QHOEOUDqOj5ABxBDQJEESEBVGU1AJE9SQNWmV0BFIV1A"
    "Vb9iQO2BaED7aW5Acnh0QEyuekBEhoBAGMqDQCcjh0D8kYpAJBeOQDCzkUC2ZpVATjKZQJQWnUApFKFAsiulQNddqUBGq61A"
    "rxSyQMqatkBPPrtAAADAQA=="
)
_LF_PARAMS_B64 = (
    "OnJ+PECuTzy9N4Y1H+mYQYqxL0Heb4I8/utUPL03hjUf6ZhBxEovQUK7hTxRS1o8vTeGNR/pmEH94y5ByxuJPA3NXzy9N4Y1"
    "H+mYQTd9LkH/kYw8C3JlPL03hjUf6ZhBcRYuQWcekDwpO2s8vTeGNR/pmEGqry1BkMGTPEopcTy9N4Y1H+mYQeRILUEKfJc8"
    "WD13PL03hjUf6ZhBHuIsQWdOmzxAeH08vTeGNR/pmEFZeyxBPjmfPHvtgTy9N4Y1H+mYQZMULEEqPaM8OjOFPL03hjUf6ZhB"
    "za0rQchapzzcjYg8vTeGNR/pmEEIRytBupKrPOb9izy9N4Y1H+mYQULgKkGn5a8824OPPL03hjUf6ZhBfXkqQTZUtDxFIJM8"
    "vTeGNR/pmEG4EipBFt+4PLHTljy9N4Y1H+mYQfOrKUH4hr08rZ6aPL03hjUf6ZhBLkUpQZNMwjzNgZ48vTeGNR/pmEFp3ihB"
    "nzDHPKZ9ojy9N4Y1H+mYQaR3KEHbM8w80pKmPL03hjUf6ZhB3xAoQQtX0Tzuwao8vTeGNR/pmEEaqidB9ZrWPJsLrzy9N4Y1"
    "H+mYQVVDJ0FlANw8fnCzPL03hjUf6ZhBkdwmQS2I4Tw+8bc8vTeGNR/pmEHMdSZBITPnPIeOvDy9N4Y1H+mYQQcPJkEcAu08"
    "CknBPL03hjUf6ZhBQ6glQf718jx6IcY8vTeGNR/pmEF+QSVBrA/5PJAYyzy9N4Y1H+mYQbraJEEPUP88Bi/QPL03hjUf6ZhB"
    "9XMkQQvcAj2fZdU8vTeGNR/pmEExDSRBWyQGPR292jy9N4Y1H+mYQWymI0F1gQk9SzbgPL03hjUf6ZhBqD8jQdnzDD310eU8"
    "vTeGNR/pmEHj2CJBCXwQPe2Q6zy9N4Y1H+mYQR9yIkGMGhQ9C3TxPL03hjUf6ZhBWgsiQenPFz0pfPc8vTeGNR/pmEGWpCFB"
    "rpwbPSiq/Ty9N4Y1H+mYQdE9IUFpgR89dv8BPb03hjUf6ZhBDdcgQax+Iz2wPQU9vTeGNR/pmEFIcCBBDJUnPTmQCD29N4Y1"
    "H+mYQYMJIEEjxSs9i/cLPb03hjUf6ZhBv6IfQYsPMD0idA89vTeGNR/pmEH6Ox9B5nQ0PX8GEz29N4Y1H+mYQTXVHkHU9Tg9"
    "I68WPb03hjUf6ZhBcG4eQf6SPT2Sbho9vTeGNR/pmEGrBx5BDE1CPVRFHj29N4Y1H+mYQeegHUGtJEc99DMiPb03hjUf6ZhB"
    "ITodQZIaTD3+OiY9vTeGNR/pmEFc0xxBcC9RPQJbKj29N4Y1H+mYQZdsHEEAZFY9lJQuPb03hjUf6ZhB0QUcQf64Wz1J6DI9"
    "vTeGNR/pmEEMnxtBLC9hPbpWNz29N4Y1H+mYQUY4G0FPx2Y9guA7Pb03hjUf6ZhBgNEaQS6CbD1ChkA9vTeGNR/pmEG6ahpB"
    "mGByPZtIRT29N4Y1H+mYQfQDGkFcY3g9MihKPb03hjUf6ZhBLp0ZQVKLfj2wJU89vTeGNR/pmEFnNhlBqWyCPcFBVD29N4Y1"
    "H+mYQaDPGEEcp4U9E31ZPb03hjUf6ZhB2WgYQXb1iD1Z2F49vTeGNR/pmEESAhhBKFiMPUhUZD29N4Y1H+mYQUubF0Goz489"
    "mfFpPb03hjUf6ZhBgzQXQW9ckz0JsW89vTeGNR/pmEG7zRZB9/6WPVaTdT29N4Y1H+mYQfJmFkG8t5o9RZl7Pb03hjUf6ZhB"
    "KgAWQT2Hnj3N4YA9vTeGNR/pmEFhmRVB/G2iPZEJhD29N4Y1H+mYQZcyFUF8bKY9VESHPb03hjUf6ZhBzssUQUSDqj1/koo9"
    "vTeGNR/pmEEDZRRB3LKuPXz0jT29N4Y1H+mYQTn+E0HO+7I9tmqRPb03hjUf6ZhBbpcTQapetz2c9ZQ9vTeGNR/pmEGiMBNB"
    "/du7PZ2VmD29N4Y1H+mYQdbJEkFcdMA9KUucPb03hjUf6ZhBCWMSQVsoxT21FqA9vTeGNR/pmEE8/BFBkPjJPbP4oz29N4Y1"
    "H+mYQW6VEUGX5c49m/GnPb03hjUf6ZhBoC4RQQzw0z3lAaw9vTeGNR/pmEHRxxBBjRjZPQoqsD29N4Y1H+mYQQFhEEG9X949"
    "hWq0Pb03hjUf6ZhBMPoPQT7G4z3Tw7g9vTeGNR/pmEFfkw9BuUzpPXM2vT29N4Y1H+mYQYwsD0HV8+495sLBPb03hjUf6ZhB"
    "ucUOQT689D2sacY9vTeGNR/pmEHlXg5Boqb6PUkryz29N4Y1H+mYQRD4DUHZWQA+QwjQPb03hjUf6ZhBOpENQRByAz4eAdU9"
    "vTeGNR/pmEFjKg1BUZwGPmIW2j29N4Y1H+mYQYvDDEH32Ak+mkjfPb03hjUf6ZhBsVwMQWAoDT5OmOQ9vTeGNR/pmEHW9QtB"
    "6ooQPgoG6j29N4Y1H+mYQfqOC0HzABQ+XJLvPb03hjUf6ZhBHSgLQdyKFz7QPfU9vTeGNR/pmEE+wQpBBykbPvYI+z29N4Y1"
    "H+mYQV5aCkHW2x4+L3oAPr03hjUf6ZhBe/MJQayjIj5LgAM+vTeGNR/pmEGYjAlB7YAmPhmXBj69N4Y1H+mYQbIlCUEAdCo+"
    "474JPr03hjUf6ZhByr4IQUl9Lj7w9ww+vTeGNR/pmEHhVwhBMZ0yPopCED69N4Y1H+mYQfXwB0Ee1DY+/Z4TPr03hjUf6ZhB"
    "B4oHQXoiOz6QDRc+vTeGNR/pmEEXIwdBrog/Po+OGj69N4Y1H+mYQSS8BkEjB0Q+QiIePr03hjUf6ZhBL1UGQUSeSD71yCE+"
    "vTeGNR/pmEE37gVBfE5NPvCCJT69N4Y1H+mYQTyHBUE2GFI+fVApPr03hjUf6ZhBPiAFQd37Vj7kMS0+vTeGNR/pmEE9uQRB"
    "3/lbPm8nMT69N4Y1H+mYQTlSBEGlEmE+ZTE1Pr03hjUf6ZhBMesDQZ5GZj4PUDk+vTeGNR/pmEEmhANBNJZrPrKDPT69N4Y1"
    "H+mYQRYdA0HUAXE+lMxBPr03hjUf6ZhBA7YCQeqJdj77KkY+vTeGNR/pmEHrTgJB4S58PiqfSj69N4Y1H+mYQc/nAUGS+IA+"
    "ZClPPr03hjUf6ZhBroABQY/ogz7qyVM+vTeGNR/pmEGIGQFBnOeGPv2AWD69N4Y1H+mYQV2yAEHt9Yk+2k5dPr03hjUf6ZhB"
    "LEsAQbcTjT6+M2I+vTeGNR/pmEHsx/9ALEGQPuQvZz69N4Y1H+mYQXP5/kCBfpM+hUNsPr03hjUf6ZhB7ir+QNaOlT40c28+"
    "Kwh+ORf7WUG3b/1A6JeXPquVcj7qtgM6LU9OQQe1/EA4qpk+RcV1PlunSTqgfkdB1vn7QNbFmz4LAnk+UK+IOlOgQkEiPvtA"
    "0OqdPgJMfD4kdK06htA+QeeB+kA3GaA+K6N/PhYo0zriqjtBJMX5QBVRoj7Dg4E+ONH5Ojn6OEHYB/lAdpKkPoc8gz7juhA7"
    "7542Qf9J+EBk3aY+4PuEPhIOJTuvhDRBmIv3QOgxqT7GwYY+buU5O6GdMkGgzPZABpCrPjSOiD5TRE876N8wQRUN9kDF960+"
    "IWGKPjMuZTtARC9B9kz1QCZpsD6COow+laZ7OyTFLUE/jPRAK+SyPkoajj6MWIk7TV4sQe/K80DRaLU+agCQPrkolTtWDCtB"
    "AwnzQBb3tz7S7JE+ukWhO4TMKUF4RvJA8466Pm7fkz6Bsa07m5woQU2D8UBhML0+KdiVPg5uujvCeidBfb/wQFTbvz7r1pc+"
    "cH3HO2xlJkEG++9AwI/CPpjbmT7B4dQ7SlslQeY170CUTcU+FeabPimd4js/WyRBGXDuQL0UyD5A9p0+3rHwO1VkI0Gbqe1A"
    "J+XKPvgLoD4mIv87t3UiQWni7EC4vs0+GCeiPir4BjyqjiFBgBrsQFSh0D52R6Q+ZY8OPIyuIEHbUetA3YzTPudspj79VxY8"
    "ztQfQXaI6kAxgdY+PZeoPjRTHjzvAB9BTL7pQCl+2T5Hxqo+UoImPH8yHkFZ8+hAnIPcPs75rD6p5i48GGkdQZgn6EBekd8+"
    "mzGvPpSBNzxfpBxBA1vnQD2n4j5zbbE+dFRAPALkG0GUjeZABsXlPhWtsz63YEk8ticbQUa/5UCA6ug+QPC1PtGnUjw5bxpB"
    "EvDkQG4X7D6sNrg+QCtcPEy6GUHwH+RAkEvvPhCAuj6O7GU8uAgZQdtO40CghvI+H8y8Pk3tbzxKWhhByXziQFfI9T6GGr8+"
    "GC96PNOuF0GyqeFAZhD5PvBqwT7MWYI8JwYXQY/V4EB7Xvw+Bb3DPj++hzweYBZBVADgQECy/z5mEMY+w0WNPJS8FUH5Kd9A"
    "rIUBP7NkyD498ZI8ZxsVQXJS3kCzNAM/h7nKPpbBmDx4fBRBtHndQALmBD95Ds0+vreePKjfE0Gzn9xAY5kGPx1jzz6r1KQ8"
    "3EQTQWHE20ChTgg/ALfRPlkZqzz8qxJBsufaQIAFCj+vCdQ+y4axPO8UEkGXCdpAxb0LP7Ba1j4KHrg8n38RQf8p2UAydw0/"
    "iKnYPiXgvjz36xBB2kjYQIUxDz+19do+M87FPOVZEEEWZtdAeewQP7M+3T5T6cw8VckPQaGB1kDKpxI/+oPfPqky1Dw2Og9B"
    "ZZvVQC9jFD/9xOE+YavbPHisDkFOs9RAWx4WPy4B5D6xVOM8DCAOQUTJ00AB2Rc/+jfmPtMv6zzklA1BMN3SQNGSGT/KaOg+"
    "DD7zPPEKDUH37tFAeEsbPwOT6j6ogPs8JoIMQX/+0EChAh0/CrbsPn78AT14+gtBqwvQQPS3Hj890e4+M1QGPdlzC0FgFs9A"
    "F2sgP/rj8D4lyAo9Pu4KQYEezkCtGyI/m+3yPg1ZDz2aaQpB8CPNQFfJIz947fQ+pgcUPeHlCUGSJsxAtXMlP+Ti9j6y1Bg9"
    "BmMJQU0my0BkGic/NM34PvfAHT374AhBByPKQP28KD+5q/o+QM0iPbBfCEGtHMlAGVsqP8B9/D5d+ic9Fd8HQSwTyEBO9Cs/"
    "mEL+PiNJLT0WXwdBdgbHQDGILT+M+f8+broyPZzfBkGD9sVAVRYvP/TQAD8eTzg9jmAGQU3jxEBJnjA/ep0BPxkIPj3Q4QVB"
    "0szDQJ0fMj/+YQI/S+ZDPUFjBUETs8JA35kzPyQeAz+m6kk9vOQEQROWwUCaDDU/kNEDPyIWUD0XZgRB1XXAQFh3Nj/oewQ/"
    "vmlWPSfnA0FaUr9Aotk3P9AcBT9/5lw9uWcDQZ4rvkABMzk/7bMFP3CNYz2Y5wJBmwG9QPqCOj/nQAY/pF9qPYxmAkE+1LtA"
    "FMk7P2PDBj80XnE9WeQBQW2jukDTBD0/CjsHP0CKeD2/YAFBAG+5QLw1Pj+Epwc/8eR/PX/bAEHANrhAUFs/P3wICD+6t4M9"
    "VlQAQWT6tkAUdUA/nV0IP4KVhz0Hlv9Akbm1QImCQT+Upgg/boyLPYl+/kDWc7RAMYNCPxHjCD8inY89tGH9QKgos0CPdkM/"
    "xBIJP0fIkz0NP/xAZNexQCNcRD9hNQk/hw6YPSQW+0BIf7BAcTNFP51KCT+UcJw9keb5QHMfr0D4+0U/MVIJPyHvoD37r/hA"
    "3ratQOx8Rz8nOwg/6YqlPaZS90AD6qhAhgVJPyD6Bz+pRKo97N71QO+7pUBnhEo/tboHPyQdrz3zU/RABIuiQMv5Sz/cfAc/"
    "IxW0Pe2t8kBFVp9A72VNP4pABz9yLbk9TOjwQLccnEANyU4/tgUHP+Nmvj2I/e5AXd2YQF8jUD9XzAY/TcLDPdHm7EA0l5VA"
    "HXVRP2SUBj+PQMk9nZvqQDNJkkB9vlI/0l0GP4nizj36EOhAQ/KOQLT/Uz+bKAY/JanUPZA45UA+kYtA9jhVP7T0BT9Rldo9"
    "//7hQOgkiEB0alY/F8IFPwGo4D01Sd5A7auEQGKUVz+6kAU/L+LmPajv2UDaJIFA7rZYP5VgBT/dRO09OrXUQCgce0BH0lk/"
    "ojEFPxHR8z3ZM85Ao8tzQJvmWj/YAwU/tfLvPakwzUA1fm5AF/RbPzDXBD/sAOo9E4fNQFmgaUDl+lw/o6sEP9c05D1V181A"
    "+L9kQDH7XT8qgQQ/ho3ePfogzkAy3F9AI/VeP79XBD8RCtk9fmPOQCL0WkDk6F8/WS8EP5Op0z1Tns5A5QZWQJvWYD/0BwQ/"
    "L2vOPdfQzkCNE1FAb75hP4jhAz8MTsk9V/rOQCoZTECEoGI/ELwDP1hRxD0KGs9AwxZHQP98Yz+FlwM/RXS/PQ8vz0BYC0JA"
    "BFRkP+JzAz8Ltro9ZzjPQNr1PEC2JWU/IFEDP+UVtj3vNM9ANNU3QDXyZT87LwM/FpOxPV4jz0A/qDJApLlmPywOAz/iLK09"
    "OALPQMVtLUAhfGc/8O0CP5XiqD3Iz85AfSQoQM05aD9/zgI/frOkPRKKzkALyyJAx/JoP9avAj/vnqA9wS7OQPdfHUArp2k/"
    "75ECP0GknD0Yu81AsOEXQBdXaj/FdAI/0MKYPdArzUCEThJApwJrP1RYAj/8+ZQ9/HzMQJqkDED3qWs/mDwCPydJkT3OqctA"
    "8OEGQCJNbD+LIQI/u6+NPV6sykBRBAFAQ+xsPyoHAj8jLYo9QX3JQJwS9j9yh20/cO0BP87Ahj0CE8hAZtzpP8gebj9Z1AE/"
    "L2qDPU9hxkD6X90/X7JuP+G7AT+8KIA9rlfEQI6W0D9OQm8/BaQBP9z3eT1t38FAdnjDP63Obz+/jAE/h8ZzPQrYvkD0/LU/"
    "kFdwPw12AT95vG09nRC7QPoZqD8Q3XA/618BP7jYZz2UOrZA3sOZP0FfcT9VSgE/URpiPZfLr0D67Io/Od5xP0g1AT9XgFw9"
    "p6umQFEKdz8="
)


def encode_q8_0(arr_f32: np.ndarray) -> bytes:
    """Symmetric block-32 int8 quantization (`34` bytes per 32 floats: `f16` scale + 32 `i8`)."""
    flat = np.ascontiguousarray(arr_f32.reshape(-1), dtype=np.float32)
    assert flat.size % 32 == 0, f"Q8_0 requires size divisible by 32, got {flat.size}"
    blocks = flat.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    quants = np.clip(np.round(blocks * inv), -127.0, 127.0).astype(np.int8)

    # Interleave [N_blocks, 2 + 32] bytes cleanly
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = quants.view(np.uint8)
    return out.tobytes()


def pack_checkpoint(ckpt_path: Path, out_path: Path, quant: str = "fp16") -> None:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "ema_generator" in raw:
        sd = raw["ema_generator"]
    elif "state_dict" in raw:
        sd = raw["state_dict"]
    elif "generator" in raw:
        sd = raw["generator"]
    else:
        sd = raw

    model_cfg = raw.get("model_config") or raw.get("config", {}).get("model", {})
    step = int(raw.get("step", 0))

    tensors: dict[str, np.ndarray] = {k: v.detach().cpu().float().numpy() for k, v in sd.items()}
    tensors["lf_table.keys"] = np.frombuffer(base64.b64decode(_LF_KEYS_B64), dtype="<f4").copy()
    tensors["lf_table.params"] = np.frombuffer(base64.b64decode(_LF_PARAMS_B64), dtype="<f4").reshape(256, 5).copy()

    entries_meta = []
    blob = bytearray()

    for name, arr in tensors.items():
        # Align each tensor offset to 16 bytes
        pad = (16 - (len(blob) % 16)) % 16
        if pad:
            blob.extend(b"\x00" * pad)
        offset = len(blob)
        shape = list(arr.shape)
        numel = int(arr.size)

        # Protect physical breath subbands & final cepstral/harmonic output heads in FP16 during Q8_0
        sensitive_fp16_head = name.startswith(("aspiration_core.", "cepstrum_head.proj2", "harmonic_head."))
        is_weight_matrix = name.endswith(".weight") and len(shape) >= 2 and "norm" not in name and "filterbank" not in name
        if (
            quant == "q8"
            and not sensitive_fp16_head
            and is_weight_matrix
            and len(shape) == 2
            and numel >= 4096
            and (numel % 32 == 0)
        ):
            dtype_tag = "q8_0"
            payload = encode_q8_0(arr)
        elif quant in ("fp16", "q8") and is_weight_matrix and numel >= 512:
            dtype_tag = "f16"
            payload = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            dtype_tag = "f32"
            payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()

        blob.extend(payload)
        entries_meta.append(
            {
                "name": name,
                "shape": shape,
                "dtype": dtype_tag,
                "offset": offset,
                "nbytes": len(payload),
            }
        )

    header_obj = {
        "format": "nhvm_v1",
        "quant": quant,
        "step": step,
        "model_config": model_cfg,
        "tensors": entries_meta,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        pad_hdr = (64 - ((8 + 8 + len(header_bytes)) % 64)) % 64
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        f.write(blob)

    sz_mb = out_path.stat().st_size / 1048576.0
    print(f"[pack] Wrote {out_path} ({quant}) -> {sz_mb:.2f} MB ({len(entries_meta)} tensors)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack NHV-ConvNeXt .ckpt into slimmed .nhvm binary for pure-Rust inference")
    ap.add_argument("--ckpt", required=True, help="Input .ckpt path")
    ap.add_argument("--output", required=True, help="Output .nhvm path")
    ap.add_argument("--quant", choices=["fp32", "fp16", "q8"], default="fp16")
    args = ap.parse_args()
    pack_checkpoint(Path(args.ckpt), Path(args.output), quant=args.quant)


if __name__ == "__main__":
    main()
