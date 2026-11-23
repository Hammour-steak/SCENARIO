"""Object encoder and global encoder (Sec. 3.1).

The object encoder maps the mass, friction, restitution and damping of every
object, its inertia tensor rotated to the current pose and its velocities to
object features at every frame. The global encoder maps gravity to a global
feature.
"""

from dataclasses import dataclass

import torch
from torch import nn

from records import dynamic_objects
from track_maps import MAX_OBJECTS

# mass, friction, restitution, inertia (xx, yy, zz, xy, xz, yz), rolling and
# spinning friction, linear and angular damping
PARAMETER_COUNT = 13
OBJECT_INPUTS = PARAMETER_COUNT + 6
GLOBAL_INPUTS = 3
OBJECT_FEATURES = 256
GLOBAL_FEATURES = 64


def object_parameters(records: list[dict], device=None) -> dict[str, torch.Tensor]:
    """Per-object parameters, padded to three objects, and gravity, in camera coordinates."""
    parameters, gravity = [], []
    for record in records:
        rows = []
        for item in dynamic_objects(record):
            inertia = item["inertia_tensor_camera_kg_m2"]
            rows.append([
                item["mass_kg"], item["friction"], item["restitution"],
                inertia[0][0], inertia[1][1], inertia[2][2],
                inertia[0][1], inertia[0][2], inertia[1][2],
                item["rolling_friction"], item["spinning_friction"],
                item["linear_damping"], item["angular_damping"],
            ])
        values = torch.tensor(rows, dtype=torch.float32, device=device)
        parameters.append(torch.cat([values, values.new_zeros((MAX_OBJECTS - len(rows), PARAMETER_COUNT))]))
        gravity.append(torch.tensor(
            record["conditioning"]["physics"]["world"]["gravity_camera_m_s2"],
            dtype=torch.float32, device=device,
        ))
    return {"parameters": torch.stack(parameters), "gravity": torch.stack(gravity)}


@dataclass
class ObjectFeatures:
    objects: torch.Tensor  # frames x objects x 256
    global_feature: torch.Tensor  # frames x 64
    log_mass: torch.Tensor  # objects
    gravity: torch.Tensor  # frames x 3, m/s^2

    def detach(self):
        return ObjectFeatures(
            *(getattr(self, k).detach() for k in ("objects", "global_feature", "log_mass", "gravity"))
        )


def normalize(material, dynamics, velocity, angular_velocity):
    return torch.cat(
        (
            torch.stack(
                (
                    material[..., 0].clamp_min(1e-6).log(),
                    material[..., 1].clamp_min(0).log1p(),
                    2 * material[..., 2] - 1,
                ),
                -1,
            ),
            dynamics[..., :6].sign() * torch.log1p(1000 * dynamics[..., :6].abs()),
            torch.log1p(dynamics[..., 6:].clamp_min(0)),
            torch.asinh(velocity),
            torch.asinh(angular_velocity / 5),
        ),
        -1,
    )


class ObjectEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Leave the global random stream to the LoRA and stream initialization.
        with torch.random.fork_rng(devices=[]):
            self.object_mlp = nn.Sequential(
                nn.Linear(OBJECT_INPUTS, 512),
                nn.SiLU(),
                nn.Linear(512, 512),
                nn.SiLU(),
                nn.Linear(512, OBJECT_FEATURES),
            )
            self.global_mlp = nn.Sequential(
                nn.Linear(GLOBAL_INPUTS, GLOBAL_FEATURES), nn.SiLU(),
                nn.Linear(GLOBAL_FEATURES, GLOBAL_FEATURES),
            )

    def forward(self, parameters, gravity, relation_inputs) -> list[ObjectFeatures]:
        """Encode every sample on the frames of its relation inputs."""
        device = parameters.device
        result = []
        for b, inputs in enumerate(relation_inputs):
            n, t = inputs.objects, inputs.frames
            k = inputs.kinematics
            velocity = k.velocity.to(device)
            omega = k.angular_velocity.to(device)
            R = k.rotation.to(device)
            material = parameters[b, :n, :3].expand(t, -1, -1)
            dynamics = parameters[b, :n, 3:].expand(t, -1, -1).clone()
            first = dynamics[0]
            I = dynamics.new_zeros((n, 3, 3))
            I[:, 0, 0], I[:, 1, 1], I[:, 2, 2] = first[:, 0], first[:, 1], first[:, 2]
            I[:, 0, 1] = I[:, 1, 0] = first[:, 3]
            I[:, 0, 2] = I[:, 2, 0] = first[:, 4]
            I[:, 1, 2] = I[:, 2, 1] = first[:, 5]
            # Rotate the inertia tensor in full precision.
            with torch.autocast(device_type=device.type, enabled=False):
                rotated = R.float() @ I.float() @ R.float().transpose(-1, -2)
            dynamics[..., :6] = torch.stack(
                (
                    rotated[..., 0, 0],
                    rotated[..., 1, 1],
                    rotated[..., 2, 2],
                    rotated[..., 0, 1],
                    rotated[..., 0, 2],
                    rotated[..., 1, 2],
                ),
                -1,
            )
            g = gravity[b].expand(t, 3)
            result.append(
                ObjectFeatures(
                    self.object_mlp(normalize(material, dynamics, velocity, omega)),
                    self.global_mlp(g / 9.81),
                    material[0, :, 0].log(),
                    g,
                )
            )
        return result
