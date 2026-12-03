from atomforge_core.registry.model_manifest import ModelManifest

mattersim_manifest = ModelManifest(
    kind="mattersim-v1",
    model_spec="atomforge_mattersim.spec:MatterSim",
    executor_cls="atomforge_mattersim.executor:MatterSimExecutor",
    supported_properties="atomforge_mattersim.definitions:MatterSimSupportedProperties",
    environment_factory_cls="atomforge_mattersim.environment:MatterSimEnvironmentFactory",
    metadata="atomforge_mattersim.definitions:MatterSimMetadata",
    resource_capabilities="atomforge_mattersim.definitions:MatterSimResourceCapabilities",
    distribution=["atomforge_mattersim"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_mattersim.definitions:mattersim_variant_info",
)
