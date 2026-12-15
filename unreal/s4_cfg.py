import unreal, os
A = int(os.environ.get("R_START", "0")); B = int(os.environ.get("R_END", "1498")); OUT = os.environ["R_OUT"]; NAME = os.environ.get("R_CFG", "RenderCfg")
W = int(os.environ.get("R_W", "1280")); Hh = int(os.environ.get("R_H", "720")); SPP = int(os.environ.get("R_SPP", "1"))
eal = unreal.EditorAssetLibrary
if eal.does_asset_exist("/Game/" + NAME): eal.delete_asset("/Game/" + NAME)
try: cfg = unreal.AssetToolsHelpers.get_asset_tools().create_asset(NAME, "/Game", unreal.MoviePipelinePrimaryConfig, None)
except Exception as e: unreal.log_error("create: %s" % e); cfg = None
if cfg is None: cfg = unreal.MoviePipelinePrimaryConfig()
o = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting); o.output_resolution = unreal.IntPoint(W, Hh); o.output_directory = unreal.DirectoryPath(OUT); o.file_name_format = "f{frame_number}"; o.zero_pad_frame_numbers = 5
o.use_custom_playback_range = True; o.custom_start_frame = A; o.custom_end_frame = B
cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase); cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)
aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting); aa.spatial_sample_count = 1; aa.temporal_sample_count = SPP; aa.override_anti_aliasing = True; aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_TSR; aa.render_warm_up_count = 24; aa.engine_warm_up_count = 24
eal.save_loaded_asset(cfg); unreal.log("CFG saved %s" % cfg.get_path_name())
