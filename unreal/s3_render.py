import unreal, os
A = int(os.environ.get("R_START", "0")); B = int(os.environ.get("R_END", "1")); OUT = os.environ.get("R_OUT", os.path.expanduser("~/OmniHumanoidUE/Saved/Renders/test"))
W = int(os.environ.get("R_W", "1280")); Hh = int(os.environ.get("R_H", "720")); SPP = int(os.environ.get("R_SPP", "1"))
sub = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem); q = sub.get_queue()
for j in list(q.get_jobs()): q.delete_job(j)
job = q.allocate_new_job(unreal.MoviePipelineExecutorJob); job.map = unreal.SoftObjectPath("/Game/Kitchen.Kitchen"); job.sequence = unreal.SoftObjectPath("/Game/KitchenSeq.KitchenSeq"); job.job_name = "kitchen"
cfg = job.get_configuration()
o = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting); o.output_resolution = unreal.IntPoint(W, Hh); o.output_directory = unreal.DirectoryPath(OUT); o.file_name_format = "f{frame_number}"; o.zero_pad_frame_numbers = 5
o.use_custom_playback_range = True; o.custom_start_frame = A; o.custom_end_frame = B; o.flush_disk_writes_per_shot = True
cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase); cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)
aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting); aa.spatial_sample_count = 1; aa.temporal_sample_count = SPP; aa.override_anti_aliasing = True; aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_TSR; aa.render_warm_up_count = 24; aa.engine_warm_up_count = 24
ex = unreal.MoviePipelinePIEExecutor(); 
def done(e, ok):
    unreal.log("RENDER FINISHED ok=%s" % ok)
    try:
        for j in q.get_jobs(): unreal.log("JOB status=%s msg=%s" % (j.get_status_progress(), j.get_status_message()))
    except Exception as ex_: unreal.log("jobinfo: %s" % ex_)
    pass
ex.on_executor_finished_delegate.add_callable(done)
sub.render_queue_with_executor_instance(ex)
